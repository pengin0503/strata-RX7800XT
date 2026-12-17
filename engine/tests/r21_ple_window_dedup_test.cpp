#include "strata/ngram/r21_ple_window_dedup.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using namespace strata::ngram::r21;

// Realistic Q8_0 Direct PLE row size: 256 elements = 8 Q8_0 blocks * 34 bytes = 272 bytes.
constexpr std::uint32_t kQ8DirectPleRowBytes = 272U;

// Deterministic synthetic PLE row byte generator keyed solely by exact (table_id, row_key).
// Guarantees two rows have identical bytes iff their (table_id, row_key) are identical.
void fill_ple_row(PleRowKey key, std::span<std::byte> dst) noexcept {
    std::uint64_t state = key.row_key ^
                          (static_cast<std::uint64_t>(key.table_id) * 0xD1B54A32D192ED03ULL) ^
                          0x94D049BB133111EBULL;
    for (std::size_t i = 0U; i < dst.size(); ++i) {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        const std::uint64_t mixed = state * 0x2545F4914F6CDD1DULL;
        dst[i] = static_cast<std::byte>((mixed >> 56U) & 0xFFU);
    }
}

// Verifies bit-exact reconstruction (Delta-KLD = 0.0) against naive (16 * T) gathers.
template <typename TableT>
void verify_bit_exact_reconstruction(const TableT& table,
                                     std::span<const PleRowKey> window_keys,
                                     std::uint32_t row_bytes) {
    const auto unique_keys = table.unique_reads();
    const auto inv_map = table.inverse_map();
    assert(inv_map.size() == window_keys.size());

    // 1. Key-level exactness invariant: unique_reads[inverse_map[i]] == window_keys[i].
    for (std::size_t i = 0U; i < window_keys.size(); ++i) {
        assert(inv_map[i] < unique_keys.size());
        assert(unique_keys[inv_map[i]] == window_keys[i]);
    }

    // 2. Byte-level exactness invariant: gathered + reconstructed bytes == naive gather bytes.
    std::vector<std::byte> naive_buf(window_keys.size() * row_bytes);
    for (std::size_t i = 0U; i < window_keys.size(); ++i) {
        fill_ple_row(window_keys[i],
                     std::span<std::byte>(naive_buf.data() + i * row_bytes, row_bytes));
    }

    std::vector<std::byte> unique_buf(unique_keys.size() * row_bytes);
    for (std::size_t u = 0U; u < unique_keys.size(); ++u) {
        fill_ple_row(unique_keys[u],
                     std::span<std::byte>(unique_buf.data() + u * row_bytes, row_bytes));
    }

    std::vector<std::byte> recon_buf(window_keys.size() * row_bytes);
    const bool ok = table.reconstruct_rows(unique_buf, recon_buf, row_bytes);
    assert(ok);
    assert(std::memcmp(naive_buf.data(), recon_buf.data(), naive_buf.size()) == 0);
}

// Builds a window of 16 n-gram head keys per token from a sequence of token IDs.
// Heads 0..3: unigram (table_id = 0..3)
// Heads 4..7: bigram  (table_id = 4..7)
// Heads 8..11: trigram (table_id = 8..11)
// Heads 12..15: 4-gram (table_id = 12..15)
std::vector<PleRowKey> build_ngram_window(const std::vector<std::uint64_t>& tokens) {
    std::vector<PleRowKey> keys;
    keys.reserve(tokens.size() * kDefaultHeadsPerToken);

    for (std::size_t t = 0U; t < tokens.size(); ++t) {
        const std::uint64_t t0 = tokens[t];
        const std::uint64_t t1 = (t >= 1U) ? tokens[t - 1U] : 0U;
        const std::uint64_t t2 = (t >= 2U) ? tokens[t - 2U] : 0U;
        const std::uint64_t t3 = (t >= 3U) ? tokens[t - 3U] : 0U;

        const std::uint64_t k_uni = t0;
        const std::uint64_t k_bi = (t1 << 20U) ^ t0;
        const std::uint64_t k_tri = (t2 << 40U) ^ (t1 << 20U) ^ t0;
        const std::uint64_t k_quad = (t3 << 48U) ^ (t2 << 32U) ^ (t1 << 16U) ^ t0;

        for (std::uint32_t h = 0U; h < kDefaultHeadsPerToken; ++h) {
            std::uint64_t row_key = 0U;
            if (h < 4U) {
                row_key = k_uni + h;
            } else if (h < 8U) {
                row_key = k_bi + h;
            } else if (h < 12U) {
                row_key = k_tri + h;
            } else {
                row_key = k_quad + h;
            }
            keys.push_back(PleRowKey{h, row_key});
        }
    }
    return keys;
}

void print_stats(const char* label, const PleWindowDedupStats& s) {
    std::cout << std::left << std::setw(34) << label
              << " | T=" << std::setw(2) << s.window_tokens
              << " | naive=" << std::setw(4) << s.naive_reads
              << " | unique=" << std::setw(4) << s.unique_reads
              << " | hits=" << std::setw(3) << s.dedup_hits
              << " | red=" << std::fixed << std::setprecision(2) << std::setw(6)
              << s.read_reduction_pct() << "%"
              << " | saved_B=" << std::setw(6) << s.saved_bytes
              << " | max_p=" << s.max_probes_observed
              << " | fb=" << s.probe_limit_fallbacks
              << "\n";
}

void test_default_off_and_single_token() {
    PleWindowDedupTable<64U, 16U, 2048U> table;

    // Highly repetitive window of T=8 tokens.
    const std::vector<std::uint64_t> rep_tokens(8U, 1001U);
    const auto keys = build_ngram_window(rep_tokens);

    // 1. Default-OFF config must NOT deduplicate.
    PleWindowDedupConfig default_cfg{};
    assert(!default_cfg.enabled);
    default_cfg.row_bytes = kQ8DirectPleRowBytes;

    assert(table.build(keys, 8U, default_cfg));
    const auto& s_off = table.stats();
    assert(!s_off.dedup_active);
    assert(s_off.naive_reads == 128U);
    assert(s_off.unique_reads == 128U);
    assert(s_off.dedup_hits == 0U);
    assert(s_off.saved_bytes == 0U);
    verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);

    // 2. Single-token T=1 with enabled=true must passthrough (min_window_tokens=2).
    const std::vector<std::uint64_t> single_tok = {42U};
    const auto single_keys = build_ngram_window(single_tok);
    PleWindowDedupConfig on_cfg{};
    on_cfg.enabled = true;
    on_cfg.row_bytes = kQ8DirectPleRowBytes;

    assert(table.build(single_keys, 1U, on_cfg));
    const auto& s_t1 = table.stats();
    assert(!s_t1.dedup_active);
    assert(s_t1.naive_reads == 16U);
    assert(s_t1.unique_reads == 16U);
    assert(s_t1.dedup_hits == 0U);
    verify_bit_exact_reconstruction(table, single_keys, kQ8DirectPleRowBytes);
}

void test_repetitive_japanese_windows() {
    PleWindowDedupTable<64U, 16U, 2048U> table;
    PleWindowDedupConfig cfg{};
    cfg.enabled = true;
    cfg.row_bytes = kQ8DirectPleRowBytes;

    // Simulated Japanese morpheme/particle stream with realistic clause repetition:
    // 10="の", 11="は", 12="を", 13="に", 14="て", 15="ます", 16="。", 17="、",
    // 20="モデル", 21="推論", 22="最適化", 23="確認", 24="実行"
    const std::vector<std::uint64_t> jp_stream = {
        20, 10, 21, 10, 22, 12, 20, 10,
        21, 10, 23, 14, 15, 16, 20, 10,
        21, 10, 22, 12, 24, 14, 15, 16,
        20, 10, 21, 10, 22, 12, 15, 16
    };

    for (std::uint32_t T : {4U, 8U, 16U, 32U}) {
        std::vector<std::uint64_t> sub(jp_stream.begin(), jp_stream.begin() + T);
        const auto keys = build_ngram_window(sub);
        assert(table.build(keys, T, cfg));

        const auto& s = table.stats();
        assert(s.dedup_active);
        assert(s.naive_reads == 16U * T);
        assert(s.unique_reads + s.dedup_hits == s.naive_reads);
        assert(s.naive_bytes == static_cast<std::uint64_t>(s.naive_reads) * kQ8DirectPleRowBytes);
        assert(s.unique_bytes == static_cast<std::uint64_t>(s.unique_reads) * kQ8DirectPleRowBytes);
        assert(s.saved_bytes == s.naive_bytes - s.unique_bytes);
        assert(s.max_probes_observed <= kMaxProbes);
        assert(s.dedup_hits > 0U);

        verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);
        if (T == 8U) print_stats("Japanese Speculative Window", s);
        if (T == 16U) print_stats("Japanese Prompt Tail", s);
        if (T == 32U) print_stats("Japanese Long Tail", s);
    }
}

void test_repetitive_code_windows() {
    PleWindowDedupTable<64U, 16U, 2048U> table;
    PleWindowDedupConfig cfg{};
    cfg.enabled = true;
    cfg.row_bytes = kQ8DirectPleRowBytes;

    // Simulated C++ code token stream with indentation, namespaces, types, delimiters:
    // 1="    ", 2="const", 3="std", 4="::", 5="uint32_t", 6="=", 7=";", 8="\n",
    // 9="if", 10="(", 11=")", 12="{", 13="}", 14="return", 15="idx", 16="+"
    const std::vector<std::uint64_t> code_stream = {
        1, 2, 3, 4, 5, 15, 6, 15,
        16, 1, 7, 8, 1, 2, 3, 4,
        5, 15, 6, 15, 7, 8, 1, 9,
        10, 15, 11, 12, 8, 1, 14, 15
    };

    for (std::uint32_t T : {8U, 16U, 32U}) {
        std::vector<std::uint64_t> sub(code_stream.begin(), code_stream.begin() + T);
        const auto keys = build_ngram_window(sub);
        assert(table.build(keys, T, cfg));

        const auto& s = table.stats();
        assert(s.dedup_active);
        assert(s.naive_reads == 16U * T);
        assert(s.unique_reads + s.dedup_hits == s.naive_reads);
        assert(s.saved_bytes == static_cast<std::uint64_t>(s.dedup_hits) * kQ8DirectPleRowBytes);
        assert(s.max_probes_observed <= kMaxProbes);
        assert(s.dedup_hits > 0U);

        verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);
        if (T == 8U) print_stats("Code Speculative Window", s);
        if (T == 16U) print_stats("Code Prompt Tail", s);
        if (T == 32U) print_stats("Code Long Tail", s);
    }
}

// Adversarial hash functor: maps EVERY key to the exact same hash value.
struct ConstantCollisionHash {
    constexpr std::uint64_t operator()(const PleRowKey&) const noexcept {
        return 0xDEADBEEFCAFEBABEULL;
    }
};

void test_adversarial_hash_collisions_and_probe_fallback() {
    PleWindowDedupTable<16U, 16U, 512U, ConstantCollisionHash> table;
    PleWindowDedupConfig cfg{};
    cfg.enabled = true;
    cfg.max_probes = 8U;
    cfg.row_bytes = kQ8DirectPleRowBytes;

    // Construct T=4 (64 lookups):
    // - 12 distinct keys that all collide to the same starting bucket!
    // - First 8 distinct keys fill probes 0..7 and MUST deduplicate when repeated.
    // - Remaining 4 distinct keys exceed the 8-probe bound and MUST trigger safe fallback.
    // - Also include keys with identical row_key but different table_id to verify
    //   exact composite equality (never hash-only or row_key-only).
    std::vector<PleRowKey> keys;
    keys.reserve(64U);
    for (std::uint32_t i = 0U; i < 64U; ++i) {
        if (i < 12U) {
            keys.push_back(PleRowKey{i % 4U, 777U + (i / 4U)});
        } else {
            // Repeat keys 0..11 cyclically.
            const std::uint32_t k = i % 12U;
            keys.push_back(PleRowKey{k % 4U, 777U + (k / 4U)});
        }
    }

    assert(table.build(keys, 4U, cfg));
    const auto& s = table.stats();
    assert(s.dedup_active);
    assert(s.naive_reads == 64U);
    assert(s.max_probes_observed == 8U);
    // Keys 0..7 appear 6 or 5 times each and deduplicate cleanly.
    // Keys 8..11 appear 5 times each and hit probe-limit fallback every time -> 20 fallbacks.
    assert(s.probe_limit_fallbacks == 20U);
    assert(s.unique_reads == 8U + 20U);
    assert(s.dedup_hits == 64U - 28U);
    assert(s.saved_bytes == static_cast<std::uint64_t>(s.dedup_hits) * kQ8DirectPleRowBytes);

    verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);
    print_stats("Adversarial All-Collide (p<=8)", s);

    // Verify custom probe limit clamping: max_probes=4 and max_probes=99 (clamped to 8).
    cfg.max_probes = 4U;
    assert(table.build(keys, 4U, cfg));
    assert(table.stats().max_probes_observed == 4U);
    assert(table.stats().probe_limit_fallbacks > 20U);
    verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);
    print_stats("Adversarial All-Collide (p<=4)", table.stats());

    cfg.max_probes = 99U;
    assert(table.build(keys, 4U, cfg));
    assert(table.stats().max_probes_observed == kMaxProbes);
    verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);
}

void test_generation_reuse_and_bounds() {
    PleWindowDedupTable<8U, 16U, 256U> table;
    PleWindowDedupConfig cfg{};
    cfg.enabled = true;
    cfg.row_bytes = kQ8DirectPleRowBytes;

    // Run 64 consecutive windows reusing the same stack-allocated table.
    for (std::uint32_t step = 0U; step < 64U; ++step) {
        std::vector<std::uint64_t> toks = {
            step * 100U + 1U, step * 100U + 2U, step * 100U + 1U, step * 100U + 2U
        };
        const auto keys = build_ngram_window(toks);
        assert(table.build(keys, 4U, cfg));
        assert(table.stats().max_probes_observed <= kMaxProbes);
        verify_bit_exact_reconstruction(table, keys, kQ8DirectPleRowBytes);
    }

    // Empty window (T=0) succeeds cleanly.
    std::vector<PleRowKey> empty_keys;
    assert(table.build(empty_keys, 0U, cfg));
    assert(table.stats().naive_reads == 0U);
    assert(table.unique_reads().empty());

    // Out-of-bounds T > MaxTokens fails cleanly without UB.
    std::vector<PleRowKey> oversized(9U * 16U);
    assert(!table.build(oversized, 9U, cfg));

    // Mismatched span size fails cleanly.
    std::vector<PleRowKey> mismatched(10U);
    assert(!table.build(mismatched, 2U, cfg));
}

// Match the former full-window planner's first physical owner, including
// the unindexed fallback after eight collisions. Keep one index through
// deferred admissions and reset it between windows and failed submissions.
template<class Hash>
void verify_incremental_owners(Hash hash) {
    constexpr std::size_t cap = 256;
    PleWindowRowOwners<cap, Hash> owners(hash);
    PleWindowDedupTable<16U, 16U, 512U, Hash> previous(hash);
    PleWindowDedupConfig cfg;
    cfg.enabled = true;
    std::array<std::uint32_t, cap> ids;
    std::array<PleRowKey, cap> keys;
    std::array<std::size_t, cap> first, actual;
    std::uint32_t state = 13;
    std::size_t checks = 0;
    for (unsigned trial = 0; trial < 1024; ++trial) {
        owners.reset();
        for (std::size_t i = 0; i < cap; ++i) {
            state = (state * 1664525u) + 1013904223u;
            const auto range = (trial % 3 == 0) ? 16u : (trial % 3 == 1 ? 129u : UINT32_MAX);
            ids[i] = i % 37 == 0 ? UINT32_MAX : (state >> 7) % range;
            keys[i] = {0, ids[i]};
        }
        for (std::size_t n = 32; n <= cap; n += 16) {
            if ((n / 16 + trial) % 5 == 0 && n < cap) continue;  // skip some prefix admissions
            if (trial % 7 == 0 && n == 112) owners.reset(); // failed submit: replay immutable prefix
            for (std::size_t i = owners.size(); i < n; ++i) actual[i] = owners.insert(ids.data(), i);
            assert(previous.build({keys.data(), n}, static_cast<uint32_t>(n / 16), cfg));
            const auto inverse = previous.inverse_map();
            std::size_t seen = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (inverse[i] == seen) first[seen++] = i;
                assert(actual[i] == first[inverse[i]]);
                ++checks;
            }
        }
    }
    // Force the packed 16-bit epoch to wrap with live stale entries.
    for (unsigned epoch = 0; epoch < 65538; ++epoch) {
        owners.reset();
        ids[0] = epoch;
        ids[1] = epoch - 1;
        ids[2] = epoch;
        assert(owners.size() == 0);
        assert(owners.insert(ids.data(), 0) == 0);
        assert(owners.insert(ids.data(), 1) == 1);
        assert(owners.insert(ids.data(), 2) == 0);
    }
    std::cout << "Incremental row owners: " << checks << " differential aliases checked\n";
}

} // namespace

int main() {
    std::cout << "=== R21 Lane 07: PLE Window Dedup Verification ===\n";
    test_default_off_and_single_token();
    test_repetitive_japanese_windows();
    test_repetitive_code_windows();
    test_adversarial_hash_collisions_and_probe_fallback();
    test_generation_reuse_and_bounds();
    verify_incremental_owners(PleRowKeyHash{});
    verify_incremental_owners(ConstantCollisionHash{});
    std::cout << "ALL TESTS PASSED (Delta-KLD = 0.0 bit-exact verified)\n";
    return 0;
}
