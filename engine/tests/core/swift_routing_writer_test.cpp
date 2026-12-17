#include "../../src/program/swift_routing_writer.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::program::RoutingWriter;
void check(bool condition) { if (!condition) std::abort(); }

int main() {
    const int32_t a[] = {0, 255, 17, 9, 8, 7, 6, 5};
    const float w[] = {0.5f, -0.0f, 1.0f, 0.25f, -2.0f, 1.0f, 2.0f, 3.0f};
    std::vector<int32_t> ids;
    for (int row = 0; row < 65; ++row)
        for (auto id : a) ids.push_back(id + row);
    auto* f = std::tmpfile();
    check(f);
    RoutingWriter t;
    t.file = f;
    t.write(3, 1, 8, a, w, 40);
    t.write(39, 65, 8, ids.data(), nullptr, 40);
    check(t.records == 66 && t.flush());
    std::rewind(f);
    for (int row = -1; row < 65; ++row) {
        uint32_t got[18];
        check(std::fread(got, sizeof(uint32_t), 18, f) == 18);
        check(got[0] == (row < 0 ? 3u : 39u) && got[1] == 8);
        for (int i = 0; i < 8; ++i) {
            check(got[2 + i] == uint32_t(a[i] + (row < 0 ? 0 : row)));
            check(got[10 + i] == (row < 0 ? std::bit_cast<uint32_t>(w[i]) : 0));
        }
    }
    check(std::fgetc(f) == EOF);
    t.write(40, 1, 8, a, w, 40);
    check(t.failed && !t.flush() && t.records == 66);
    std::fclose(f);
#if defined(__linux__)
    RoutingWriter bad;
    bad.file = std::fopen("/dev/full", "wb");
    if (bad.file) {
        bad.write(3, 1, 8, a, w, 40);
        check(!bad.flush() && bad.failed);
        std::fclose(bad.file);
    }
#endif
}
