// Linux, real DirectFile. Bound every case with CTest's timeout: the
// regressions were waits for completions which could never arrive.
#include "strata/ngram/ple_reader.hpp"
#include <cstdlib>
#include <limits>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include <unistd.h>
using strata::ngram::PleReader;

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s (%s)\n", __LINE__, #expr, err.c_str()); return 1; } } while (0)
int main(int argc, char** argv) {
    std::string err;
    unsetenv("STRATA_PLE_RAM_NOPIN");
    unsetenv("STRATA_PLE_CP2_PATH");
    unsetenv("STRATA_PLE_PAIR_PAGES");
    unsetenv("STRATA_STRICT_ZERO_SSD");
    char path[] = "/tmp/strata-ple-test-XXXXXX";
    int fd = mkstemp(path);
    REQUIRE(fd >= 0);
    struct Cleanup { const char* name; ~Cleanup() { unlink(name); } } cleanup{path};
    constexpr unsigned page = 4096;
    std::vector<uint8_t> src(4 * page);
    for (unsigned i = 0; i < src.size(); ++i) src[i] = (i / page + i) % 251;
    REQUIRE(write(fd, src.data(), src.size()) == (ssize_t) src.size());
    REQUIRE(close(fd) == 0);
    const uint32_t rows[]{0, 1, 2, 3};
    std::vector<uint8_t> dst(src.size());
    PleReader rd;
    REQUIRE(argc == 2);
    const std::string mode = argv[1];
    if (mode == "short") {
        REQUIRE(!rd.open(path, 0, 5, 1, 0, err, false, page));
        REQUIRE(err.find("past the end") != std::string::npos);
        REQUIRE(!rd.is_open());
    } else if (mode == "closed") {
        REQUIRE(!rd.collect(rd.issue(rows, 1, dst.data()), err));
        REQUIRE(!err.empty());
    } else {
        const bool worker = mode == "worker";
        REQUIRE(worker || mode == "caller");
        REQUIRE(rd.open(path, 0, 4, 1, 0, err, worker, page));
        rd.set_injected_delay_us(10000);
        auto earlier = rd.issue(rows, 4, dst.data());
        auto rejected = rd.issue(nullptr, 1, dst.data());
        REQUIRE(!rd.collect(rejected, err));
        REQUIRE(err.find("null rows") != std::string::npos);
        REQUIRE(!rd.collect(earlier, err));
        REQUIRE(err.find("null rows") != std::string::npos);
        rd.set_injected_delay_us(0);
    }
    for (bool threaded : {false, true}) {
        REQUIRE(rd.open(path, 0, 4, 1, 0, err, threaded, page));
        dst.assign(src.size(), 0);
        REQUIRE(rd.collect(rd.issue(rows, 4, dst.data()), err));
        REQUIRE(dst == src);
        rd.close();
        // Non-finite fault injection must not leave a worker or caller permanently polling.
        REQUIRE(rd.open(path, 0, 4, 4, 16, err, threaded, page));
        rd.set_injected_delay_us(std::numeric_limits<double>::infinity());
        REQUIRE(rd.collect(rd.issue(rows, 4, dst.data()), err));
        REQUIRE(rd.stats().late_injected == 0 && rd.cache_size() == 4);
        const auto capacity = rd.stats().read_us.capacity();
        rd.reset_stats();
        REQUIRE(capacity && rd.stats().read_us.empty() && rd.stats().read_us.capacity() == capacity);
        std::vector<uint32_t> repeated(129, 1);
        repeated.back() = 7;
        dst.assign(repeated.size() * page, 255);
        REQUIRE(rd.collect(rd.issue(repeated.data(), repeated.size(), dst.data()), err));
        REQUIRE(rd.stats().reads == 0 && rd.stats().cache_hits == 128);
        for (size_t i = 0; i < 128; ++i)
            REQUIRE(std::equal(src.begin() + page, src.begin() + 2 * page, dst.begin() + i * page));
        REQUIRE(std::all_of(dst.end() - page, dst.end(), [](uint8_t b) { return b == 0; }));
        rd.close();
    }
}
