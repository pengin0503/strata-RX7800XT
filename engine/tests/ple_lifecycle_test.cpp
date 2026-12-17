// Linux, real DirectFile. Bound every case with CTest's timeout: the
// regressions were waits for completions which could never arrive.
#include "strata/ngram/ple_reader.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include <atomic>
#include <array>
#include <cstring>
#include <thread>
#include <cstdlib>
#include <limits>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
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
    if (mode == "caller") {
        // A normal atomic replacement of a local file must not pair its
        // new payload with an old GGUF header the caller already opened.
        const int checked = ::open(path, O_RDONLY | O_CLOEXEC);
        REQUIRE(checked >= 0);
        struct Fd { int fd; ~Fd() { ::close(fd); } } anchor{checked};
        const std::string original = std::string(path) + ".old";
        REQUIRE(::rename(path, original.c_str()) == 0);
        struct Restore {
            const std::string& original;
            const char* path;
            ~Restore() { ::rename(original.c_str(), path); }
        } restore{original, path};
        std::vector<uint8_t> replacement(src.size(), 0xe1);
        fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        REQUIRE(fd >= 0);
        REQUIRE(write(fd, replacement.data(), replacement.size()) == (ssize_t)replacement.size());
        REQUIRE(close(fd) == 0);
        for (bool resident : {false, true}) {
            if (resident) {
                setenv("STRATA_PLE_RAM_NOPIN", "1", 1);
                setenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", "0", 1);
            }
            REQUIRE(rd.open(path, 0, 4, 1, 0, err, false, page, 0, checked));
            REQUIRE(rd.has_ram_table() == resident);
            REQUIRE(rd.collect(rd.issue(rows, 4, dst.data()), err) && dst == src);
            rd.close();
            unsetenv("STRATA_PLE_RAM_NOPIN");
        }
    }
    if (mode == "worker") {
        // A sparse resident table straddles the buffered read-ahead window
        // and starts mid-page. Exercise both ends of the copied span.
        constexpr unsigned rb = 136, start = 192, n = (34u << 20) / rb;
        const uint32_t ids[]{0, ((32u << 20) - start) / rb, ((32u << 20) - start) / rb + 1, n - 1};
        FILE* f = std::fopen(path, "wb");
        REQUIRE(f);
        for (const auto id : ids) {
            std::array<uint8_t, rb> row{};
            for (unsigned i = 0; i < rb; ++i) row[i] = uint8_t(17 + id + i);
            REQUIRE(std::fseek(f, start + id * rb, SEEK_SET) == 0);
            REQUIRE(std::fwrite(row.data(), 1, row.size(), f) == row.size());
        }
        REQUIRE(std::fclose(f) == 0);
        REQUIRE(setenv("STRATA_PLE_RAM_NOPIN", "1", 1) == 0);
        REQUIRE(setenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", "0", 1) == 0);
        REQUIRE(rd.open(path, start, n, 1, 0, err, true, rb));
        REQUIRE(rd.has_ram_table());
        std::array<uint8_t, 4 * rb> out{};
        REQUIRE(rd.collect(rd.issue(ids, 4, out.data()), err));
        for (unsigned i = 0; i < out.size(); ++i)
            REQUIRE(out[i] == uint8_t(17 + ids[i / rb] + i % rb));
        REQUIRE(rd.snapshot().reads == 0);
        rd.close();
        unsetenv("STRATA_PLE_RAM_NOPIN");
        f = std::fopen(path, "wb");
        REQUIRE(f && std::fwrite(src.data(), 1, src.size(), f) == src.size());
        REQUIRE(std::fclose(f) == 0);
    }
    if (mode == "short") {
        REQUIRE(!rd.open(path, 0, 0, 1, 0, err, false, page));
        REQUIRE(!rd.is_open());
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
        // A reopened reader must not inherit a previous test's injected delay.
        rd.close();
        REQUIRE(rd.open(path, 0, 4, 1, 0, err, worker, page));
        REQUIRE(rd.collect(rd.issue(rows, 1, dst.data()), err));
        REQUIRE(rd.stats().late_injected == 0);
        rd.close();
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
    if (mode == "worker" || mode == "caller") {
        // One set forces every row to collide. Model first-free fill and
        // second-chance eviction independently; check every touch and wrap.
        constexpr uint32_t rb = 136;
        REQUIRE(rd.open(path, 0, 32, 1, 8, err, mode == "worker", rb));
        std::array<uint32_t, 8> keys;
        keys.fill(UINT32_MAX);
        std::array<bool, 8> ref{};
        size_t hand = 0, used = 0, hits = 0;
        uint32_t rng = 37;
        for (unsigned i = 0; i < 512; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const uint32_t row = i < 16 ? i / 2 : (rng >> 16) % 13;
            size_t w = std::find(keys.begin(), keys.end(), row) - keys.begin();
            if (w != keys.size()) {
                ++hits;
            } else if (used < keys.size()) {
                w = used++;
            } else {
                while (ref[hand]) {
                    ref[hand] = false;
                    hand = (hand + 1) % keys.size();
                }
                w = hand;
                hand = (hand + 1) % keys.size();
            }
            keys[w] = row;
            ref[w] = true;
            REQUIRE(rd.collect(rd.issue(&row, 1, dst.data()), err));
            REQUIRE(!std::memcmp(dst.data(), src.data() + row * rb, rb));
            REQUIRE(rd.cache_size() == used && rd.stats().cache_hits == hits);
        }
        rd.close();
    }
    if (mode == "worker") {
        // A RAM-backed open may elide the I/O worker, not the requested
        // multi-client ticket / statistics contract. Include Swift-width raw
        // and unaligned CP2-to-FP32 reads, OOB zeroing and reverse collects.
        constexpr unsigned clients = 6, reps = 256, batch = 16, dim = 128;
        for (bool cp2 : {false, true}) {
            const unsigned rb = cp2 ? dim * sizeof(float) : 136u;
            if (cp2) {
                unsetenv("STRATA_PLE_RAM_NOPIN");
                setenv("STRATA_PLE_CP2_PATH", path, 1);
                constexpr unsigned packed = strata::ngram::ple_cp2_row_bytes(dim);
                const strata::ngram::PleCp2FileHeader hdr{{'P','L','C','P'}, 1, 4, dim, packed};
                FILE* f = std::fopen(path, "wb");
                REQUIRE(f && std::fwrite(&hdr, sizeof hdr, 1, f) == 1);
                for (unsigned row = 0; row < 4; ++row) {
                    std::array<uint8_t, packed> raw{};
                    const float value = static_cast<float>(row + 10);
                    std::memcpy(raw.data(), &value, sizeof value);
                    REQUIRE(std::fwrite(raw.data(), raw.size(), 1, f) == 1);
                    for (unsigned j = 0; j < dim; ++j)
                        std::memcpy(src.data() + row * rb + j * sizeof value, &value, sizeof value);
                }
                REQUIRE(std::fclose(f) == 0);
            } else {
                setenv("STRATA_PLE_RAM_NOPIN", "1", 1);
                setenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", "0", 1);
            }
            if (cp2) {
                REQUIRE(!rd.open(path, 0, 3, 1, 0, err, true, rb));
                REQUIRE(!rd.is_open() && err.find("n_vocab") != std::string::npos);
                REQUIRE(setenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", "9999999999999999999999999", 1) == 0);
                REQUIRE(!rd.open(path, 0, 4, 1, 0, err, true, rb));
                REQUIRE(!rd.is_open() && err.find("headroom") != std::string::npos);
                REQUIRE(setenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", "0", 1) == 0);
            }
            REQUIRE(rd.open(path, 0, 4, 1, 0, err, true, rb));
            std::atomic<unsigned> ready{0}, errors{0};
            std::vector<std::thread> pool;
            for (unsigned c = 0; c < clients; ++c) pool.emplace_back([&,c]() {
                std::array<uint8_t, dim * sizeof(float) + 1> out[batch];
                std::array<PleReader::Ticket, batch> tickets;
                std::string msg;
                ++ready;
                while (ready < clients) std::this_thread::yield();
                for (unsigned r = 0; r < reps; ++r) {
                    for (unsigned j = 0; j < batch; ++j) {
                        const uint32_t row = (c + r + j) % 5;
                        tickets[j] = rd.issue(&row, 1, out[j].data() + 1);
                    }
                    for (unsigned j = batch; j--;) {
                        const unsigned row = (c + r + j) % 5;
                        const auto* got = out[j].data() + 1;
                        if (!rd.collect(tickets[j], msg) ||
                            (row == 4 ? !std::all_of(got, got + rb, [](uint8_t x) { return x == 0; })
                                      : std::memcmp(got, src.data() + row * rb, rb) != 0)) ++errors;
                    }
                }
            });
            for (auto& t : pool) t.join();
            REQUIRE(errors == 0);
            auto stats = rd.snapshot();
            REQUIRE(stats.requests == clients * reps * batch && stats.reads == 0);
            REQUIRE(!rd.collect(rd.issue(nullptr, 1, dst.data()), err));
            REQUIRE(!rd.collect(rd.issue(rows, 1, dst.data()), err));
            rd.close();
        }
    }
}
