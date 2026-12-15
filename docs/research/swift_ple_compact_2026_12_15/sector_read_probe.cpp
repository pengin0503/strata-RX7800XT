#include "strata/platform/direct_file.hpp"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const int ro = open(argv[1], O_RDONLY | O_CLOEXEC);
    if (ro < 0) return 2;
    struct statx stx{};
    const int sx = statx(ro, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx);
    printf("statx=%d mask=%x memory=%u offset=%u\n", sx, stx.stx_mask, stx.stx_dio_mem_align, stx.stx_dio_offset_align);
    strata::platform::DirectFile f;
    std::string e;
    if (!f.open(argv[1], e)) { puts(e.c_str()); return 3; }
    const uint32_t d = f.enable_subpage_reads();
    if (!d) { puts("SKIP: no explicit subpage DIO capability"); return 77; }
    std::vector<uint8_t> oracle(8192);
    void* buf = f.alloc_aligned(8192);
    if (!buf) return 4;
    constexpr unsigned K = 23;
    for (unsigned j = 0; j < K; ++j) {
        const uint64_t off = (uint64_t)(j*17 + 1) * d;
        if (off >= f.size()) break;
        const uint32_t count = (j % (4096/d) + 1) * d;
        const auto n = pread(ro, oracle.data(), count, (off_t)off);
        if (n <= 0 || !f.submit(off, buf, count, j, e)) { puts(e.c_str()); return 5; }
        strata::platform::Completion c;
        if (f.wait(&c, 1, 5000) != 1 || !c.ok || c.tag != j || c.bytes != n ||
            std::memcmp(buf, oracle.data(), c.bytes)) return 6;
    }
    // The last 1-4 KiB extent can finish with a partial sector. Never
    // manufacture bytes or attempt the rest with a misaligned destination.
    const uint64_t last = (f.size() - 1) / d * d;
    const auto n = pread(ro, oracle.data(), d, (off_t)last);
    if (n <= 0 || !f.submit(last, buf, d, K, e)) return 7;
    strata::platform::Completion tail;
    if (f.wait(&tail, 1, 5000) != 1 || !tail.ok || tail.tag != K ||
        tail.bytes != n || std::memcmp(buf, oracle.data(), tail.bytes)) return 8;
    f.close();
    close(ro);
    f.free_aligned(buf);
    printf("PASS: aligned buffers with %u-byte offset/length, oracle short EOF %u bytes\n", d, tail.bytes);
}
