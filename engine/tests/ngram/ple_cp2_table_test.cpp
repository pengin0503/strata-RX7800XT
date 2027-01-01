// Integration fixture for tools/test_convert_ple_to_cp2.py. Deliberately links the real
// host PleTable and PleReader, not a parallel implementation of the production path.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s (%s)\n", __LINE__, #expr, err.c_str()); return 1; } } while (0)

int main(int argc, char** argv) {
    using namespace strata::kernels;
    constexpr auto dim = PLE_HEAD_DIM;
    static_assert(dim == 128 && PLE_ROW_BYTES_Q8_0 == 136, "compile fixture with q4_lite geometry");
    constexpr unsigned n = 41;
    constexpr auto rb = strata::ngram::ple_cp2_row_bytes(dim);
    static_assert(rb == 48);
    std::string err;
    CHECK(argc == 4);
    const std::string mode(argv[3]);
    if (mode.starts_with("meta")) {
        strata::GgufFile g(argv[1]);
        auto c = ple_artifact_consts();
        const auto original = c;
        const bool ok = read_swift_ple_consts(g, c, err);
        CHECK(ok == (mode != "meta_bad"));
        CHECK(ok == err.empty());
        if (mode == "meta_ok") {
            CHECK(c.mult[0] == UINT64_MAX && c.mult[1] == 123 && c.mult[2] == 456);
            CHECK(c.offset[15] == UINT32_MAX - 1 && c.vocab[15] == 2);
            int32_t token = 23, prev[] = {2, 3};
            uint32_t ids[PLE_N_HEADS];
            ngram_rows(&token, prev, 1, c, ids);
            CHECK(ids[15] == UINT32_MAX - 1);
        } else CHECK(!std::memcmp(&c, &original, sizeof c));
        return 0;
    }
    unsetenv("STRATA_PLE_RAM_DECODE");
    unsetenv("STRATA_R21_PLE_WINDOW_DEDUP");
    unsetenv("STRATA_PLE_CHECK");
    setenv("STRATA_PLE_CP2_PATH", argv[2], 1);
    setenv("STRATA_STRICT_ZERO_SSD", "1", 1);
    // This tiny functional fixture is not a board capacity qualification.
    // Keep an actual reserve and also exercise deterministic denial below.
    setenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", mode == "headroom" ? "9223372036854775807" : "1", 1);
    PleIoOptions io;
    io.mode = mode == "mmap" ? PleIo::Mmap : PleIo::Direct;
    if (mode == "budget") io.cp2_available_bytes = rb * n;
    PleTable table;
    const bool opened = table.open(argv[1], err, io);
    if (mode != "ok") {
        CHECK(!opened && !table.is_open());
        CHECK(err.find(mode) != std::string::npos);
        return 0;
    }
    CHECK(opened && std::string(table.format()) == "CP2" && table.table_bytes() == rb * n);
    std::ifstream f(argv[2], std::ios::binary);
    f.seekg(sizeof(strata::ngram::PleCp2FileHeader));
    std::vector<uint8_t> packed(n * rb);
    CHECK(f.read(reinterpret_cast<char*>(packed.data()), packed.size()));
    std::vector<float> expected((n + 1) * dim);
    for (unsigned i = 0; i < n; ++i)
        strata::ngram::ple_cp2_dequantize_row(packed.data() + i * rb, dim, expected.data() + i * dim);
    std::vector<uint32_t> rows(32 * PLE_N_HEADS);
    std::vector<float> result(rows.size() * dim, -1);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = (7 + i * 5) % (n + 1);
    auto match = [&](size_t count) {
        for (size_t i = 0; i < count; ++i)
            if (!std::equal(result.begin() + dim * i, result.begin() + dim * (i + 1),
                            expected.begin() + dim * rows[i])) return false;
        return true;
    };
    table.read_row(rows[0], result.data());
    CHECK(match(1));
    table.prefetch_rows(rows.data());
    CHECK(table.issue(rows.data()) && table.collect(result.data(), err) && match(PLE_N_HEADS));
    table.prefetch_rows(rows.data() + PLE_N_HEADS);
    CHECK(table.gather_batch(rows.data(), 3, result.data(), err) && match(3 * PLE_N_HEADS));
    CHECK(table.gather_batch(rows.data(), 32, result.data(), err) && match(rows.size()));
    CHECK(table.io_report().find("0 SSD reads") != std::string::npos);
    CHECK(table.io_report().find("resident decode") == std::string::npos);
    table.close();
    // Decoding packed CP2 directly from the immutable resident table
    // must not switch precision or interpret its bytes as Q8_0.
    setenv("STRATA_PLE_RAM_DECODE", "1", 1);
    CHECK(table.open(argv[1], err, io));
    bool packed_q8 = true;
    CHECK(table.gather_batch(rows.data(), 32, result.data(), err, &packed_q8));
    CHECK(!packed_q8 && match(rows.size()));
    CHECK(table.io_report().find("resident decode=512 rows") != std::string::npos);
    CHECK(table.io_report().find("0 SSD reads") != std::string::npos);
    CHECK(table.bytes_read() == 512 * rb);
    // Scalar and MTP paths keep the same ticket lifecycle with no raw
    // bounce. The table is immutable, but the caller's rows need not be.
    uint32_t scalar[PLE_N_HEADS];
    std::copy_n(rows.data(), PLE_N_HEADS, scalar);
    CHECK(table.issue(scalar));
    scalar[0] = UINT32_MAX;
    CHECK(!table.issue(rows.data()));
    CHECK(!table.collect(nullptr, err));
    CHECK(table.collect(result.data(), err) && match(PLE_N_HEADS));
    CHECK(!table.collect(result.data(), err));
    CHECK(table.io_report().find("resident decode=528 rows") != std::string::npos);

    table.prefetch_rows(rows.data());
    table.prefetch_rows(rows.data());
    table.prefetch_batch(rows.data(), 3);
    table.prefetch_rows(rows.data() + 3 * PLE_N_HEADS);
    CHECK(table.gather_batch(rows.data(), 3, result.data(), err));
    CHECK(match(3 * PLE_N_HEADS));
    CHECK(table.io_report().find("resident decode=576 rows") != std::string::npos);
    CHECK(table.io_report().find("ple io: 592 rows") != std::string::npos);
    // Drain to a scalar match, with untouched slots and absent IDs.
    table.prefetch_batch(rows.data(), 2);
    CHECK(table.issue(rows.data()));
    CHECK(table.collect(result.data(), err) && match(PLE_N_HEADS));
    CHECK(table.io_report().find("resident decode=592 rows") != std::string::npos);
    CHECK(table.io_report().find("ple io: 624 rows") != std::string::npos);
    table.prefetch_batch(rows.data(), 2);
    CHECK(table.issue(rows.data()));
    table.close();
    CHECK(!table.collect(result.data(), err));
    unsetenv("STRATA_PLE_CP2_PATH");
    // Real 136-byte Swift Direct row path: keep the fixture in RAM to run
    // without O_DIRECT. Repeated head IDs, distinct 16-ID token keys.
    setenv("STRATA_PLE_RAM_NOPIN", "1", 1);
    for (int t = 0; t < 4; ++t)
        for (int h = 0; h < PLE_N_HEADS; ++h)
            rows[t * PLE_N_HEADS + h] = h < 8 ? h : h + (t % 4) * 8;
    rows[3 * PLE_N_HEADS + 15] = UINT32_MAX;
    std::vector<float> baseline(4 * PLE_N_HEADS * dim);
    CHECK(table.open(argv[1], err, io));
    table.prefetch_batch(rows.data(), 4);
    CHECK(table.gather_batch(rows.data(), 4, baseline.data(), err));
    CHECK(table.io_report().find("ple io: 64 rows") != std::string::npos);
    CHECK(table.io_report().find("R21") == std::string::npos);
    table.close();
    CHECK(table.open(argv[1], err, io));
    CHECK(table.issue(rows.data() + 3 * PLE_N_HEADS));
    CHECK(table.collect(result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data() + 3 * PLE_N_HEADS * dim, PLE_N_HEADS * dim * sizeof(float)) == 0);
    table.prefetch_batch(rows.data(), 3);
    // A partial hit must read only missing token keys. Resident misses
    // can also borrow bytes; discarded slots still count as prefetch.
    setenv("STRATA_PLE_PARTIAL_PREFETCH", "0", 1);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("resident decode=80 rows") != std::string::npos);
    CHECK(table.io_report().find("ple io: 80 rows") != std::string::npos);
    // Turning on the diagnostic after issue stays safe (verify directly
    // against immutable encoded bytes rather than stale slot storage).
    table.prefetch_batch(rows.data(), 4);
    setenv("STRATA_PLE_CHECK", "1", 1);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    unsetenv("STRATA_PLE_CHECK");
    table.close();
    setenv("STRATA_R21_PLE_WINDOW_DEDUP", "1", 1);
    CHECK(table.open(argv[1], err, io));
    table.prefetch_batch(rows.data(), 4);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 40 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=24 rows") != std::string::npos);
    CHECK(table.bytes_read() == 64 * PLE_ROW_BYTES_Q8_0);
    // The real MTP producer issues a token at a time, then verify
    // prefetches the same IDs again. Don't delay the original issue.
    for (int t = 0; t < 4; ++t) table.prefetch_rows(rows.data() + t * PLE_N_HEADS);
    table.prefetch_batch(rows.data(), 4);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 80 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=48 rows") != std::string::npos);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("resident decode=64 rows") != std::string::npos);
    // A requested already-packed prompt must retain the Q8 transfer.
    packed_q8 = false;
    CHECK(table.gather_batch(rows.data(), 32, result.data(), err, &packed_q8) && packed_q8);
    CHECK(table.io_report().find("resident decode=64 rows") != std::string::npos);
    // Holding a compact ticket must not corrupt subsequent slots. Force
    // resolution via the scalar API, then reuse the cleared store.
    table.prefetch_batch(rows.data(), 3);
    table.prefetch_rows(rows.data() + 3 * PLE_N_HEADS);
    CHECK(table.issue(rows.data() + 2 * PLE_N_HEADS));
    CHECK(table.collect(result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data() + 2 * PLE_N_HEADS * dim, PLE_N_HEADS * dim * sizeof(float)) == 0);
    table.prefetch_rows(rows.data() + 3 * PLE_N_HEADS);
    CHECK(table.gather_batch(rows.data() + 3 * PLE_N_HEADS, 1, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data() + 3 * PLE_N_HEADS * dim, PLE_N_HEADS * dim * sizeof(float)) == 0);
    for (const char* extend : {"0", "1"}) {
        setenv("STRATA_PLE_PARTIAL_PREFETCH", extend, 1);
        table.prefetch_batch(rows.data(), 2);
        CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
        CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    }
    // Mixed ticket arities, non-compacted gaps, reused complete keys,
    // permutation and partial-prefix misses across the full bounded store.
    std::vector<uint32_t> mix(16 * PLE_N_HEADS);
    std::vector<float> reference(mix.size() * dim);
    for (unsigned trial = 0; trial < 256; ++trial) {
        const size_t total = 1 + trial % 16;
        for (size_t i = 0; i < total * PLE_N_HEADS; ++i) {
            const auto t = i / PLE_N_HEADS, h = i % PLE_N_HEADS;
            mix[i] = uint32_t((h + ((t % 3 || h >= 8) ? (trial + 7) * (t % 11) : 0)) % (n + 1));
        }
        for (size_t at = 0; at < total;) {
            const size_t count = std::min(total - at, 1 + (trial / 16 + at) % 5);
            table.prefetch_batch(mix.data() + at * PLE_N_HEADS, count);
            at += count;
        }
        if (trial % 3 == 1) mix[0] = UINT32_MAX;
        std::rotate(mix.begin(), mix.begin() + (trial / 16 % total) * PLE_N_HEADS,
                    mix.begin() + total * PLE_N_HEADS);
        CHECK(table.gather_batch(mix.data(), total, result.data(), err));
        CHECK(table.gather_batch(mix.data(), total, reference.data(), err));
        CHECK(std::memcmp(result.data(), reference.data(), total * PLE_N_HEADS * dim * sizeof(float)) == 0);
    }
    // No matching prefetch: use a fresh, compact R21 scratch, not the
    // previous ticket map. Resident-decode has priority when requested.
    table.close();
    unsetenv("STRATA_PLE_RAM_DECODE");
    CHECK(table.open(argv[1], err, io));
    packed_q8 = true;
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err, &packed_q8) && !packed_q8);
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 40 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=24 rows") != std::string::npos);
    CHECK(table.bytes_read() == 64 * PLE_ROW_BYTES_Q8_0);
    // Even when a draft token was not an exact match, its encoded
    // bigram rows can satisfy the accepted window. No extension required.
    setenv("STRATA_PLE_PARTIAL_PREFETCH", "0", 1);
    table.close();
    CHECK(table.open(argv[1], err, io));
    table.prefetch_rows(rows.data());
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 40 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=24 rows") != std::string::npos);
    CHECK(table.io_report().find("Q8 dequant skipped=24 rows") != std::string::npos);
    table.prefetch_rows(rows.data());
    CHECK(table.gather_batch(rows.data() + PLE_N_HEADS, 3, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data() + PLE_N_HEADS * dim, 3 * PLE_N_HEADS * dim * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 80 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=48 rows") != std::string::npos);
    CHECK(table.io_report().find("Q8 dequant skipped=40 rows") != std::string::npos);
    // A full set of stale tokens cannot be extended. Reuse individual
    // matching heads without publishing a new token slot or changing order.
    std::vector<uint32_t> full(16 * PLE_N_HEADS);
    for (size_t j = 0; j < full.size(); ++j) full[j] = j % PLE_N_HEADS;
    for (size_t j = 0; j < 16; ++j) full[j * PLE_N_HEADS + 15] = 16 + j;
    setenv("STRATA_PLE_PARTIAL_PREFETCH", "1", 1);
    table.prefetch_batch(full.data(), 16);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 120 rows") != std::string::npos);
    // Probe chains and invalid rows: randomly permuted and stale prefetch
    // keys must not turn a hash collision into a match.
    for (uint32_t trial = 1; trial <= 128; ++trial) {
        const size_t count = 1 + trial % 16;
        for (size_t i = 0; i < full.size(); ++i)
            full[i] = (i % 5 == 0) ? UINT32_MAX : uint32_t((i * trial + 11) % (n + 1));
        table.prefetch_batch(full.data(), 1 + trial / 8 % 16);
        for (size_t j = 0; j < count * PLE_N_HEADS; ++j) {
            if ((j + trial) % 3 == 0) full[j] = (trial + j) % n;
            table.read_row(full[j], reference.data() + j * dim);
        }
        CHECK(table.gather_batch(full.data(), count, result.data(), err));
        CHECK(!std::memcmp(result.data(), reference.data(), count * PLE_N_HEADS * dim * sizeof(float)));
    }
    // A scalar issue may only share some heads with a rejected draft.
    // Both the caller's IDs and the prefetch slot can change before collect.
    table.close();
    CHECK(table.open(argv[1], err, io));
    table.prefetch_rows(rows.data());
    std::copy_n(rows.data() + PLE_N_HEADS, PLE_N_HEADS, scalar);
    CHECK(table.issue(scalar));
    std::fill_n(scalar, PLE_N_HEADS, UINT32_MAX);
    table.prefetch_rows(rows.data() + 3 * PLE_N_HEADS);
    CHECK(table.collect(result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data() + PLE_N_HEADS * dim, PLE_N_HEADS * dim * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 40 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=8 rows") != std::string::npos);
    CHECK(table.issue(rows.data() + 3 * PLE_N_HEADS));
    CHECK(table.collect(result.data(), err));
    CHECK(std::memcmp(result.data(), baseline.data() + 3 * PLE_N_HEADS * dim, PLE_N_HEADS * dim * sizeof(float)) == 0);
    // A *different* token can be assembled entirely from the first two.
    // Its dependency-only ticket must also work with a later issue/collect
    // that hands the old raw store back to the next prefetch.
    std::vector<uint32_t> composite(rows.begin(), rows.begin() + PLE_N_HEADS);
    std::vector<float> combined(baseline.begin(), baseline.begin() + PLE_N_HEADS * dim);
    for (int h = 9; h < PLE_N_HEADS; h += 2) {
        composite[h] = rows[PLE_N_HEADS + h];
        std::copy_n(baseline.data() + (PLE_N_HEADS + h) * dim, dim, combined.data() + h * dim);
    }
    table.close();
    CHECK(table.open(argv[1], err, io));
    table.prefetch_batch(rows.data(), 2);
    CHECK(table.issue(composite.data()));
    CHECK(table.collect(result.data(), err));
    CHECK(std::memcmp(result.data(), combined.data(), combined.size() * sizeof(float)) == 0);
    CHECK(table.io_report().find("ple io: 24 rows") != std::string::npos);
    CHECK(table.io_report().find("R21 saved=16 rows") != std::string::npos);
    for (bool resident : {false, true}) {
        table.close();
        if (resident) setenv("STRATA_PLE_RAM_DECODE", "1", 1);
        CHECK(table.open(argv[1], err, io));
        table.prefetch_batch(rows.data(), 2);
        table.prefetch_rows(composite.data());
        table.prefetch_rows(rows.data() + 2 * PLE_N_HEADS);
        CHECK(table.gather_batch(composite.data(), 1, result.data(), err));
        CHECK(std::memcmp(result.data(), combined.data(), combined.size() * sizeof(float)) == 0);
        CHECK(table.io_report().find("ple io: 32 rows") != std::string::npos);
        CHECK(table.io_report().find("R21 saved=32 rows") != std::string::npos);
        table.prefetch_batch(rows.data(), 2);
        table.prefetch_rows(composite.data());
        CHECK(table.issue(composite.data()));
        table.prefetch_rows(rows.data() + 3 * PLE_N_HEADS);
        CHECK(table.collect(result.data(), err));
        CHECK(std::memcmp(result.data(), combined.data(), combined.size() * sizeof(float)) == 0);
        CHECK(table.io_report().find("ple io: 72 rows") != std::string::npos);
        CHECK(table.io_report().find("resident decode") == std::string::npos);
    }
    table.close();
    setenv("STRATA_PLE_CHECK", "1", 1);
    CHECK(table.open(argv[1], err, io));
    table.prefetch_batch(rows.data(), 4);
    CHECK(table.gather_batch(rows.data(), 4, result.data(), err));
    CHECK(table.io_report().find("ple io: 64 rows") != std::string::npos);
    CHECK(table.io_report().find("R21") == std::string::npos);
    CHECK(std::memcmp(result.data(), baseline.data(), baseline.size() * sizeof(float)) == 0);
    table.close();
    unsetenv("STRATA_PLE_CHECK");
    unsetenv("STRATA_STRICT_ZERO_SSD");
    io.mode = PleIo::Mmap;
    CHECK(table.open(argv[1], err, io) && std::string(table.format()) == "Q8_0");
    CHECK(table.table_bytes() == n * PLE_ROW_BYTES_Q8_0);
}
