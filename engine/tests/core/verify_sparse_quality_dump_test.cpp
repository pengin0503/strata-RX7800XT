#include "../../src/core/verify_sparse_quality_dump.hpp"

#include <cassert>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::core::sparse_quality_dump;

int main() {
    for (const char* s : {"", "-", "28", "28:", ":30", "-1:4", "28:28", "28:37",
                          "28:35x", "1048576:1048577", "9223372036854775810:9223372036854775814"})
        assert(!Range::parse(s).valid());
    assert(!Range::parse(nullptr).valid());
    const auto range = Range::parse("28:36");
    assert(range.valid() && Range::parse("1048568:1048576").valid());
    assert(range.rows(24, 3) == std::make_pair(0, 0));
    assert(range.rows(26, 5) == std::make_pair(2, 3));
    assert(range.rows(32, 1) == std::make_pair(0, 1));
    assert(range.rows(33, 8) == std::make_pair(0, 3));
    assert(range.rows(36, 2) == std::make_pair(0, 0));

    std::FILE* f = std::tmpfile();
    assert(f);
    Writer writer(range);
    int copies = 0;
    auto copy = [&](float* p, int first, int n) {
        ++copies;
        for (int i = 0; i < n * kSwiftVocab; ++i) p[i] = float(first);
        return true;
    };
    assert(writer.append(f, 24, 1, kSwiftVocab, copy));
    assert(writer.append(f, 25, 3, kSwiftVocab, copy));
    assert(writer.append(f, 26, 5, kSwiftVocab, copy));
    assert(writer.append(f, 31, 8, kSwiftVocab, copy));
    assert(writer.append(f, 37, 3, kSwiftVocab, copy));
    assert(copies == 2);
    assert(std::ftell(f) == 24 + 5 * 24 + (3 + 5) * kSwiftVocab * 4);
    std::rewind(f);
    char head[5] = {};
    assert(std::fread(head, 1, 4, f) == 4 && std::strcmp(head, "SLOG") == 0);
    std::int64_t fenced_at = 0;
    assert(std::fseek(f, 8, SEEK_SET) == 0 && std::fread(&fenced_at, 8, 1, f) == 1 && fenced_at == 28);
    std::fseek(f, 0, SEEK_END);
    const auto before = std::ftell(f);
    // Failed copies and overlapping requests cannot be resumed with the same file.
    assert(!writer.append(f, 36, 1, kSwiftVocab, copy));
    assert(!writer.append(f, 38, 1, kSwiftVocab, copy));
    assert(std::ftell(f) == before && copies == 2);
    std::fclose(f);

    f = std::tmpfile();
    assert(f);
    Writer bad(Range::parse("0:8"));
    assert(!bad.append(f, 0, 1, kSwiftVocab, [](float*, int, int) { return false; }));
    assert(!bad.append(f, 1, 1, kSwiftVocab, copy));
    assert(std::ftell(f) == 0);
    std::fclose(f);
    return 0;
}
