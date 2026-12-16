#include "strata/platform/direct_file.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
using strata::platform::DirectFile;
using strata::platform::Completion;
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--pool") == 0)
        setenv("STRATA_AIO_DISABLE", "1", 1);
    char name[] = "/tmp/strata-direct-test-XXXXXX";
    int fd = mkstemp(name);
    if (fd < 0) return 1;
    close(fd);
    static_assert(strata::platform::round_up_sector_alignment(512, 4096) == 4096);
    static_assert(strata::platform::direct_subpage_alignment(512,4096) == 512);
    static_assert(strata::platform::direct_subpage_alignment(1024,512) == 1024);
    static_assert(strata::platform::direct_subpage_alignment(2048,4096) == 2048);
    static_assert(strata::platform::direct_subpage_alignment(256,512) == 0);
    static_assert(strata::platform::direct_subpage_alignment(0,4096) == 0);
    static_assert(strata::platform::direct_subpage_alignment(4096,512) == 0);
    static_assert(strata::platform::direct_subpage_alignment(1024,8192) == 0);
    static_assert(strata::platform::direct_subpage_alignment(512,768) == 0);
    static_assert(strata::platform::direct_subpage_alignment(2048,0) == 0);
    static_assert(strata::platform::round_up_sector_alignment(8192, 4096) == 8192);
    static_assert(strata::platform::round_up_sector_alignment(4096, 12288) == 16384);
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        { std::ofstream f(name, std::ios::binary); std::string bytes(4096 * 16 + 17, 'x'); f.write(bytes.data(), bytes.size()); }
        DirectFile f;
        std::string error;
        setenv("STRATA_IO_THREADS", "4", 1);   // the pool's size (out-of-range values are clamped to 1..64)
        check(f.open(name, error), error.c_str());
        check(f.sector_alignment() >= DirectFile::alignment() && (f.sector_alignment() & (f.sector_alignment() - 1)) == 0,
              "sector_alignment must be power-of-two >= 4096");
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        check(!f.submit(0, memory, 4096, DirectFile::WAKE_TAG, error), "reserved wake tag accepted");
        check(error.find("tag") != std::string::npos, "missing reserved-tag diagnostic");
        const strata::platform::ReadReq batch[] = {
            {0, memory, 4096, 500},
            {4096, static_cast<char*>(memory) + 4096, 4096, DirectFile::WAKE_TAG},
        };
        check(f.submit_batch(batch, 2, error) == 0, "bad tag did not reject the entire batch");
        for (unsigned i = 0; i < 17; ++i)
            check(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error.c_str());
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        check(!f.submit(512, memory, 512, 900, error), "relaxed I/O active before opt-in");
        if (const uint32_t narrow = f.enable_subpage_reads()) {
            check(!f.submit(narrow, static_cast<char*>(memory)+1, narrow, 901, error), "odd memory accepted");
            check(!f.submit(narrow+1, memory, narrow, 901, error), "odd data offset accepted");
            check(!f.submit(narrow, memory, narrow-1, 901, error), "odd byte count accepted");
            check(f.submit(narrow, memory, narrow, 901, error), error.c_str());
            check(f.wait(&c, 1, 5000) == 1 && c.ok && c.bytes == narrow && c.tag == 901, "subpage read failed");
            check(std::all_of((char*)memory, (char*)memory+narrow, [](char x) { return x == 'x'; }),
                  "subpage read differed");
        }
        // Mix a wake with a full batch and drain only three completions
        // at a time. Repeated fills cross deque block boundaries on pread.
        for (unsigned round = 0; round < 40; ++round) {
            strata::platform::ReadReq jobs[17];
            for (unsigned i = 0; i < 17; ++i)
                jobs[i] = {i * 4096u, static_cast<char*>(memory) + i * 4096, 4096, 17 * round + i};
            check(f.submit_batch(jobs, 17, error) == 17, "incomplete batch");
            f.wake();
            unsigned mask = 0, wakes = 0;
            for (int pending = 18; pending > 0;) {
                Completion result[3];
                const int n = f.wait(result, 3, 5000);
                check(n > 0 && n <= pending, "expected batch completion");
                pending -= n;
                for (int i = 0; i < n; ++i) {
                    const auto& item = result[i];
                    if (item.tag == DirectFile::WAKE_TAG) { ++wakes; continue; }
                    const auto slot = item.tag - 17 * round;
                    check(slot < 17 && item.ok && item.bytes == (slot == 16 ? 17u : 4096u), "bad batch result");
                    mask |= 1u << slot;
                }
            }
            check(mask == (1u << 17) - 1 && wakes == 1, "lost or duplicated completion");
        }
        check(f.submit(0, memory, 4096, 99, error), error.c_str());
        f.close(); // Must drain outstanding buffer writes before returning.
        std::memset(memory, 0, 4096);
        check(f.open(name, error), error.c_str());
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        check(!f.submit(512, memory, 512, 900, error), "relaxed I/O carried across reopen");
        check(f.submit(0, memory, 4096, 100, error), error.c_str());
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        f.close();
        DirectFile::free_aligned(memory); unlink(name);
        std::cout << "direct_file_async: passed queued reads, short EOF, wake, close drain, reopen\n";
        return 0;
    } catch (const std::exception& e) {
        DirectFile::free_aligned(memory); unlink(name);
        std::cerr << e.what() << '\n'; return 1;
    }
}
