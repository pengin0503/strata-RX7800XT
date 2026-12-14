// Integration fixture for tools/test_convert_ple_to_cp2.py. Deliberately links the real
// host PleTable and PleReader, not a parallel implementation of the production path.
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
    setenv("STRATA_PLE_CP2_PATH", argv[2], 1);
    setenv("STRATA_STRICT_ZERO_SSD", "1", 1);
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
    table.close();
    unsetenv("STRATA_PLE_CP2_PATH");
    unsetenv("STRATA_STRICT_ZERO_SSD");
    io.mode = PleIo::Mmap;
    CHECK(table.open(argv[1], err, io) && std::string(table.format()) == "Q8_0");
    CHECK(table.table_bytes() == n * PLE_ROW_BYTES_Q8_0);
}
