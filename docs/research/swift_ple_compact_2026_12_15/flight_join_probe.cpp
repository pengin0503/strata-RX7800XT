// Real Linux DirectFile, synthetic raw table. Prove the production ngram
// and partial-prefetch contracts with no model download and no SSD writes.
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_prefetch_slots.hpp"
#include "strata/ngram/ple_reader.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/magic.h>
#include <string>
#include <sys/vfs.h>
#include <unistd.h>

int main() {
    using namespace strata;
    constexpr uint64_t base = 192;
    constexpr size_t rb = 136, heads = kernels::PLE_N_HEADS;
    const auto c = kernels::ple_artifact_consts();
    const uint64_t count = c.offset[heads-1] + c.vocab[heads-1];
    std::array<uint32_t, heads*2> old{};
    std::array<uint32_t, heads*3> want{};
    int32_t t = 1141, matched_t = 173, fresh_t = 89;
    const int32_t prev0[] = {71, 19}, prev1[] = {82, 19}, matched_prev[] = {70, 84}, fresh_prev[] = {5, 6};
    kernels::ngram_rows(&t, prev0, 1, c, old.data());
    kernels::ngram_rows(&matched_t, matched_prev, 1, c, old.data() + heads);
    std::copy_n(old.data() + heads, heads, want.data()); // already exact token-key matched
    kernels::ngram_rows(&t, prev1, 1, c, want.data() + heads);
    kernels::ngram_rows(&fresh_t, fresh_prev, 1, c, want.data() + 2*heads);
    unsigned common = 0;
    for (size_t i = 0; i < heads; ++i) common += old[i] == want[heads + i];
    if (common == 0 || common == heads) return 2;

    char path[] = "/tmp/strata-ple-flight-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 3;
    struct Cleanup { const char* name; int fd; ~Cleanup() { close(fd); unlink(name); } } scratch{path, fd};
    struct statfs fs{};
    if (fstatfs(fd, &fs) || fs.f_type != TMPFS_MAGIC) {
        std::fputs("SKIP: this test requires /tmp on tmpfs\n", stderr);
        return 77;
    }
    if (ftruncate(fd, base + count * rb) != 0) return 4;
    const auto mark = [&](uint32_t row) {
        std::array<uint8_t, rb> raw{};
        for (size_t j = 0; j < rb; ++j) raw[j] = (uint8_t)((row + j) % 251);
        return pwrite(fd, raw.data(), rb, base + (uint64_t)row * rb) == (ssize_t)rb;
    };
    for (const auto row : old) if (!mark(row)) return 5;
    for (const auto row : want) if (!mark(row)) return 5;

    unsetenv("STRATA_PLE_RAM_NOPIN");
    unsetenv("STRATA_PLE_CP2_PATH");
    setenv("STRATA_PLE_LAZY_ROW_CACHE", "1", 1);
    setenv("STRATA_PLE_RETIRED_PAGES", "1", 1);
    setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
    uint64_t baseline = 0, joined_reads = 0;
    for (bool share : {false, true, true, false}) {
        setenv("STRATA_PLE_JOIN_INFLIGHT", share ? "1" : "0", 1);
        ngram::PleReader r;
        std::string err;
        // Caller mode deterministically submits A then B without reaping
        // A. Both a completed-but-unreaped read and one still in progress
        // can be safely reused.
        if (!r.open(path, base, count, 64, 1u << 20, err, false, rb)) { puts(err.c_str()); return 6; }
        ngram::PlePrefetchSlots<heads,16,320,ngram::PleReader::Ticket> slots;
        if (!slots.append(r, old.data(), 2, rb)) return 7;
        size_t matched[16]; bool used[16] = {};
        if (slots.match_window(r, want.data(), 3, rb, true, matched, used)) return 8;
        for (size_t i = slots.size(); i-- > 0;)
            if (!slots.collect(r, i, err)) { puts(err.c_str()); return 9; }
        std::array<uint8_t, rb> truth{};
        for (size_t i = 0; i < want.size(); ++i) {
            if (pread(fd, truth.data(), rb, base + (uint64_t)want[i] * rb) != (ssize_t)rb ||
                std::memcmp(truth.data(), slots.raw(matched[i/heads], rb) + (i%heads)*rb, rb)) return 10;
        }
        const auto st = r.snapshot();
        if (st.joined_rows < (share ? common : 0u) || (!share && st.joined_rows)) return 11;
        if (share) {
            if (st.reads >= baseline || (joined_reads && st.reads != joined_reads)) return 12;
            joined_reads = st.reads;
        } else {
            if (baseline && st.reads != baseline) return 13;
            baseline = st.reads;
        }
        printf("join=%d matching heads=%u reads=%llu bytes=%llu joined=%llu; exact raw oracle\n",
            share, common, (unsigned long long)st.reads, (unsigned long long)st.bytes,
            (unsigned long long)st.joined_rows);
    }
}
