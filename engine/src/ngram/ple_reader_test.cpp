// src/ngram/ple_reader_test.cpp - plan v0.3 P2: the direct SSD row reader against ground truth.
//
//   ple_reader_test --selftest [--dir D]        synthetic table file; CPU and disk only, no model, no GPU
//   ple_reader_test --q8-transfer-time FILE   warm direct Q8 host staging only; see docs/SWIFT_Q4LITE_AB.md
//   ple_reader_test --gguf SHARD2 [--rows N]    the real table: Direct vs Mmap bytes for N random rows (+ the
//                                               16 rows of every token in --tokens FILE), with read latencies
//
// Every row the synthetic table holds encodes its own index, so a wrong offset, a straddle mishandled or a
// dedup slot mixed up shows as a mismatch rather than as plausible data.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/direct_file.hpp"
#include "zen5_avx512_table_lookup.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace {
bool env_flag_nonzero(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return false;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    return end != raw && v != 0;
}
}  // namespace
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <set>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#if defined(__GLIBC__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
static std::atomic<long> refault_hints_observed{0};
extern "C" int madvise(void* address, size_t size, int advice) noexcept {
    if (advice == MADV_WILLNEED) refault_hints_observed.fetch_add(1, std::memory_order_relaxed);
    return (int)::syscall(SYS_madvise, address, size, advice);
}
#endif
#include <sys/wait.h>
#endif

namespace ng = strata::ngram;
namespace k = strata::kernels;
using strata::platform::now_us;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                            \
    do {                                                         \
        if (!(c)) {                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                   \
            std::fprintf(stderr, "\n");                          \
            ++g_fail;                                            \
        }                                                        \
    } while (0)

constexpr uint64_t HEADER = 192;   // the real shard's data offset, so rows are misaligned the same way

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), rb);
    }
    return (bool) f;
}

bool check_rows(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    std::vector<uint8_t> out(rows.size() * rb, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) { CHECK(false, "%s: collect failed: %s", what, err.c_str()); return false; }
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

/// issue() folds the rows of one ticket that share a 4 KiB page into one read (PR #4910: a small stack buffer for up to 64
/// misses, a reusable vector above that, sorted by offset and merged in one pass).  The bytes are checked as always; here the
/// counters too: `requests` grows by the rows asked for, and `dedup_rows` by (rows read - distinct pages), worked out from the
/// row numbers alone.  Needs a reader without a row cache (a cached row is not a miss).
bool check_coalescing(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    const ng::ReaderStats before = rd.snapshot();
    if (!check_rows(rd, rows, n_rows, rb, what)) return false;
    const ng::ReaderStats after = rd.snapshot();
    std::set<uint64_t> pages;
    size_t misses = 0;
    for (uint32_t r : rows)
        if (r < n_rows) { ++misses; pages.insert((HEADER + (uint64_t) r * rb) / 4096 * 4096); }
    CHECK(after.requests - before.requests == rows.size(), "%s: requests grew by %llu, not %zu", what,
          (unsigned long long) (after.requests - before.requests), rows.size());
    CHECK(after.dedup_rows - before.dedup_rows == misses - pages.size(), "%s: dedup_rows grew by %llu, not %zu", what,
          (unsigned long long) (after.dedup_rows - before.dedup_rows), misses - pages.size());
    return true;
}

/// THE BF16 TABLE, and the claim it rests on.  A bfloat16 is literally the top half of a float32, so widening
/// one is a shift: exact for every value, normal or not, with no rounding to hide behind.  These patterns are
/// the ones a lossy path would break on - the subnormals and the NaN/inf encodings a saturating cast to FP8
/// would collapse - so a table that came back through the FP8 route would not reproduce all of them.
void bf16_widening_is_exact() {
    const uint16_t bits[] = {0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f7f, 0xff7f,  // 0, -0, 1, -1, max, -max
                             0x0001, 0x8001, 0x007f, 0x7f80, 0xff80,          // smallest subnormals, +-inf
                             0x7fc0, 0x7f81, 0x4049, 0xc249, 0x3c75};        // NaN, signalling NaN, 3.14, -3.14
    for (uint16_t b : bits) {
        uint8_t row[2 * k::PLE_HEAD_DIM];
        std::memset(row, 0, sizeof row);
        row[0] = (uint8_t) b;                       // little-endian: the low byte first
        row[1] = (uint8_t) (b >> 8);
        float out[k::PLE_HEAD_DIM];
        k::bf16_dequant_row(row, out);
        uint32_t want = (uint32_t) b << 16, got;
        std::memcpy(&got, &out[0], sizeof got);
        CHECK(got == want, "bf16 0x%04x widened to 0x%08x, not 0x%08x", b, got, want);
        bool tail_zero = true;                      // one element under test must not have shifted the rest
        for (int j = 1; j < k::PLE_HEAD_DIM; ++j) tail_zero = tail_zero && out[j] == 0.0f;
        CHECK(tail_zero, "bf16 0x%04x: the rest of the row is not zero", b);
    }
}

/// EVERY FORMAT OF THE TABLE, END TO END (table-driven: one entry in `k::ple_formats()` is one run here). A minimal
/// PLE-only GGUF holds `rows` rows of that format's row size, each filled with bytes that encode the row, and both I/O
/// modes must return exactly what the format's own dequantizer makes of those bytes - so the row width, the offset
/// and the type lookup all have to be right for every format, not only for IQ4_NL.
uint32_t gguf_type_id(const char* name) {
    static const struct { const char* name; uint32_t id; } ids[] = {
        {"IQ4_NL", 20}, {"Q4_0", 2}, {"Q4_1", 3}, {"Q5_0", 6}, {"Q5_1", 7}, {"Q8_0", 8}, {"BF16", 30}, {"F8_E4M3", 24}, {"NVFP4", 24}};
    for (const auto& e : ids)
        if (std::strcmp(e.name, name) == 0) return e.id;
    return 0xFFFFFFFFu;
}

// `claimed_rows` is the row count the header states; `rows` rows are actually written (equal unless a test lies)
std::string write_format_table(const std::string& dir, const k::PleFormatInfo& f, uint32_t rows, uint64_t claimed_rows = 0, uint32_t singleton_axes = 0) {
    const std::string path = dir + "/ple_format_selftest.gguf";
    std::ofstream out(path, std::ios::binary);
    if (!out) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return {}; }
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    const uint64_t n_kv = f.needs_scale ? 3 : 1;
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(n_kv, 8);
    head += str("general.architecture") + le(8u, 4) + str("strata-ple");
    if (f.needs_scale) {
        const float scale = 0.75f;
        uint32_t sb;
        std::memcpy(&sb, &scale, 4);
        head += str("strata.ple.format") + le(8u, 4) + str(f.id == k::PleFormat::NVFP4 ? "nvfp4x16" : "f8_e4m3");
        head += str("strata.ple.scale") + le(6u, 4) + le(sb, 4);       // 6 = FLOAT32
    }
    head += str("per_layer_token_embd.weight") + le(2u + singleton_axes, 4);
    head += le(f.id == k::PleFormat::NVFP4 ? (uint64_t) f.row_bytes : (uint64_t) k::PLE_HEAD_DIM, 8) + le(claimed_rows != 0 ? claimed_rows : (uint64_t) rows, 8);
    for (uint32_t i = 0; i < singleton_axes; ++i) head += le(1ull, 8);
    head += le(gguf_type_id(f.name), 4) + le(0ull, 8);
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(f.row_bytes);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, f.row_bytes, r.data());
        out.write((const char*) r.data(), (std::streamsize) f.row_bytes);
    }
    out.close();
    return out ? path : std::string();
}

#if defined(__linux__) && defined(__GLIBC__)
// #11078: observe calls from the production gather, not a simulated row policy.
// The separate process restores the parent's memlock limit and persistent team.
void refault_advice_after_denied_lock(const std::string& dir) {
    const pid_t pid = ::fork();
    if (pid == 0) {
        struct rlimit lim{};
        if (::setrlimit(RLIMIT_MEMLOCK, &lim) != 0) _exit(2);
        const auto& fmt = k::ple_format_info(k::PleFormat::IQ4_NL);
        constexpr unsigned rows = 512;
        const auto path = write_format_table(dir, fmt, rows);
        std::string err;
        bool lock_bypassed = false;
        for (int arm : {0, 1}) {
            ::setenv("STRATA_PLE_REFAULT_HINT", arm ? "1" : "0", 1);
            k::PleIoOptions io; io.mode = k::PleIo::Mmap; io.lock = true;
            k::PleTable t;
            if (!t.open(path, err, io)) _exit(3);
            if (t.locked()) { lock_bypassed = true; break; } // CAP_IPC_LOCK or sanitizer-intercepted mlock
            for (size_t tokens : {4u,128u}) {
                std::vector<uint32_t> ids(tokens*k::PLE_N_HEADS);
                for (size_t i=0; i<ids.size(); ++i) ids[i]=(i*13)%rows;
                std::vector<float> out(ids.size()*k::PLE_HEAD_DIM);
                const long before = refault_hints_observed.load();
                if (!t.gather_batch(ids.data(),tokens,out.data(),err) ||
                    (refault_hints_observed.load()>before) != bool(arm)) _exit(4);
                std::vector<uint8_t> raw(fmt.row_bytes);
                float ref[k::PLE_HEAD_DIM];
                for (size_t i=0; i<ids.size(); ++i) {
                    expected_row(ids[i],fmt.row_bytes,raw.data());
                    fmt.dequant(raw.data(),1.0f,ref);
                    if (std::memcmp(out.data()+i*k::PLE_HEAD_DIM,ref,sizeof(ref))) _exit(5);
                }
            }
        }
        std::remove(path.c_str());
        _exit(lock_bypassed ? 77 : 0);
    }
    int st = 0;
    const bool joined = pid>0 && ::waitpid(pid,&st,0)==pid;
    if (joined && WIFEXITED(st) && WEXITSTATUS(st)==77) {
        std::fprintf(stderr,"skipped refault advice: locked pages despite RLIMIT_MEMLOCK=0\n");
        return;
    }
    CHECK(joined && WIFEXITED(st) && WEXITSTATUS(st)==0, "refault advice/bytes failed: status %d", st);
}
#endif

void format_round_trip(const std::string& dir, const k::PleFormatInfo& f, uint32_t rows, uint32_t singleton_axes = 0) {
    CHECK(gguf_type_id(f.name) != 0xFFFFFFFFu, "%s: no GGUF type id in this test", f.name);
    CHECK(f.row_bytes > 0 && f.row_bytes <= (uint32_t) k::PLE_ROW_BYTES_MAX, "%s: row_bytes %u out of range", f.name, f.row_bytes);
    const std::string path = write_format_table(dir, f, rows, 0, singleton_axes);
    if (path.empty()) { CHECK(false, "%s: no table was written", f.name); return; }
    std::mt19937 rng(13);
    std::vector<uint32_t> want(rows);
    for (uint32_t i = 0; i < rows; ++i) want[i] = rng() % rows;
    want[0] = 0;
    want[1] = rows - 1;
    for (k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
        const char* name = mode == k::PleIo::Direct ? "direct" : "mmap";
        k::PleTable t;
        std::string err;
        k::PleIoOptions io;
        io.mode = mode;
        io.max_inflight = 8;
        io.cache_rows = 0;
        CHECK(t.open(path, err, io), "%s: open in %s mode: %s", f.name, name, err.c_str());
        if (g_fail) break;
        CHECK(std::strcmp(t.format(), f.name) == 0, "%s: format() says \"%s\"", f.name, t.format());
        CHECK(t.rows() == rows, "%s: rows %llu, not %u", f.name, (unsigned long long) t.rows(), rows);
        // The residency policy in generate.cpp sizes the table with table_bytes(); it must be the file's own
        // row count x row bytes in both modes, and 0 once the table is closed.
        CHECK(t.table_bytes() == (uint64_t) rows * f.row_bytes, "%s: %s: table_bytes %llu, not %u x %u", f.name, name,
              (unsigned long long) t.table_bytes(), rows, f.row_bytes);
        std::vector<uint8_t> raw(f.row_bytes);
        float got[k::PLE_HEAD_DIM], ref[k::PLE_HEAD_DIM];
        for (uint32_t r : want) {
            t.read_row(r, got);
            expected_row(r, f.row_bytes, raw.data());
            f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
            if (std::memcmp(got, ref, sizeof got) != 0) {
                CHECK(false, "%s: %s: row %u differs from the format's own dequantizer", f.name, name, r);
                break;
            }
        }
        // the 16-row path a token takes, one batch
        float tok[16 * k::PLE_HEAD_DIM];
        uint32_t rows16[16];
        for (int h = 0; h < 16; ++h) rows16[h] = want[(size_t) h + 2];
        t.gather(rows16, tok);
        for (int h = 0; h < 16; ++h) {
            expected_row(rows16[h], f.row_bytes, raw.data());
            f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
            CHECK(std::memcmp(tok + (size_t) h * k::PLE_HEAD_DIM, ref, sizeof ref) == 0, "%s: %s: gather head %d differs", f.name, name, h);
        }
        // A single issue/collect must also reuse an exact prefetch, even
        // if another token is prefetched before its result is consumed.
        if (mode == k::PleIo::Direct) {
            const auto requested = [&] {
                unsigned long long n = 0;
                return std::sscanf(t.io_report().c_str(), "ple io: %llu rows", &n) == 1 ? n : ~0ull;
            };
            const auto before = requested();
            uint32_t other[16];
            for (int h = 0; h < 16; ++h) other[h] = (rows16[h] + 1) % rows;
            t.prefetch_rows(other);
            t.prefetch_rows(rows16);
            CHECK(t.issue(rows16), "%s: prefetched issue", f.name);
            CHECK(requested() == before + 32, "%s: hit unnecessarily reissued 16 rows", f.name);
            t.prefetch_rows(other);
            float actual[16 * k::PLE_HEAD_DIM];
            CHECK(t.collect(actual, err), "%s: prefetched collect: %s", f.name, err.c_str());
            CHECK(!std::memcmp(tok, actual, sizeof tok), "%s: reused prefetch was overwritten", f.name);
            t.wait_prefetches();
            CHECK(t.issue(rows16) && t.collect(actual, err), "%s: plain issue after hit", f.name);
            CHECK(requested() == before + 64, "%s: stale prefetch reuse", f.name);
        }
        // a prompt chunk: gather_batch over more rows than one prefetch window (4096), one of them past the table's end
        {
            const size_t nt = 700, nr = nt * 16;     // 11200 rows, three windows
            std::vector<uint32_t> br(nr);
            for (size_t i = 0; i < nr; ++i) br[i] = want[i % want.size()];
            br[5000] = rows + 7;   // Direct must supply zero raw bytes even into fresh prompt storage
            std::vector<float> bo(nr * k::PLE_HEAD_DIM);
            std::string e2;
            const uint64_t pb0 = strata::core::progress().beats.load();
            CHECK(t.gather_batch(br.data(), nt, bo.data(), e2), "%s: %s: gather_batch: %s", f.name, name, e2.c_str());
            // #4682 (mapped table: #3952): one beat for the serve watchdog per 4096-row window, so demand faults that are slow but moving are not "no progress"
            if (mode == k::PleIo::Mmap) CHECK(strata::core::progress().beats.load() - pb0 >= 3, "%s: %s: gather_batch beat %llu times for 3 windows", f.name, name, (unsigned long long) (strata::core::progress().beats.load() - pb0));
            size_t bad = 0;
            for (size_t i = 0; i < nr && !g_fail; ++i) {
                if (br[i] >= rows) {
                    if (mode == k::PleIo::Direct) {
                        std::memset(raw.data(), 0, f.row_bytes);
                        f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
                        bad += std::memcmp(bo.data() + i * k::PLE_HEAD_DIM, ref, sizeof ref) != 0;
                    } else {
                        for (int d = 0; d < k::PLE_HEAD_DIM; ++d) bad += bo[i * k::PLE_HEAD_DIM + d] != 0.0f;
                    }
                    continue;
                }
                expected_row(br[i], f.row_bytes, raw.data());
                f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
                bad += std::memcmp(bo.data() + i * k::PLE_HEAD_DIM, ref, sizeof ref) != 0;
            }
            CHECK(bad == 0, "%s: %s: gather_batch differs in %zu rows", f.name, name, bad);
            // The transfer opt-in must report the actual layout, not the requested one.
            // The preceding ticket, out-of-range row and final straddling rows all use the same reader.
            const bool direct_q8 = mode == k::PleIo::Direct && f.id == k::PleFormat::Q8_0 &&
                                   !env_flag_nonzero("STRATA_PLE_CHECK");
            std::vector<float> dest(bo.size() + 2, -987.5f);
            bool packed = !direct_q8;
            if (direct_q8) {
                CHECK(t.issue(rows16), "Q8 pending issue");
                packed = true;
                CHECK(!t.gather_batch(br.data(), nt, dest.data() + 1, e2, &packed) && !packed, "pending row accepted or marked packed");
                CHECK(t.collect(dest.data() + 1, e2) && !std::memcmp(dest.data() + 1, tok, sizeof tok), "pending row lost");
                t.prefetch_rows(br.data());
                CHECK(t.gather_batch(br.data(), 1, dest.data() + 1, e2, &packed) && !packed &&
                      !std::memcmp(dest.data() + 1, bo.data(), sizeof tok), "short prefetch layout");
                t.prefetch_rows(br.data() + 16);
            }
            const auto before = t.bytes_read();
            CHECK(t.gather_batch(br.data(), nt, dest.data() + 1, e2, &packed), "%s: transfer: %s", f.name, e2.c_str());
            CHECK(packed == direct_q8, "%s: %s: wrong transfer layout", f.name, name);
            if (packed) {
                CHECK(t.bytes_read() - before == nr * f.row_bytes, "Q8 bytes_read mismatch");
                const auto* bytes = reinterpret_cast<const uint8_t*>(dest.data() + 1);
                for (size_t i = 0; i < nr && !g_fail; ++i) {
                    if (br[i] >= rows) std::memset(raw.data(), 0, f.row_bytes);
                    else expected_row(br[i], f.row_bytes, raw.data());
                    CHECK(!std::memcmp(bytes + i * f.row_bytes, raw.data(), f.row_bytes), "Q8 row %zu changed", i);
                }
                CHECK(dest[1 + nr * f.row_bytes / sizeof(float)] == -987.5f, "Q8 wrote past packed end");
            } else if (!direct_q8) {
                CHECK(!std::memcmp(dest.data() + 1, bo.data(), bo.size() * sizeof(float)), "%s: FP32 fallback differs", f.name);
            }
            CHECK(dest.front() == -987.5f && dest.back() == -987.5f, "transfer guard overwritten");
        }
    }
#if defined(__linux__)
    // Lose the last byte *after* opening a valid table. A failed ticket must not publish even
    // some valid rows or leave the preceding slot's packed flag set for the next gather.
    if (f.id == k::PleFormat::Q8_0 && !std::getenv("STRATA_PLE_RAM_NOPIN")) {
        k::PleTable t;
        std::string err;
        k::PleIoOptions io;
        io.cache_rows = 0;
        CHECK(t.open(path, err, io), "Q8 short-read fixture: %s", err.c_str());
        k::PleTable plain;
        CHECK(plain.open(path, err, io), "Q8 FP32 short-read fixture: %s", err.c_str());
        if (t.is_open() && plain.is_open()) {
            std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
            std::vector<uint32_t> ids(32 * k::PLE_N_HEADS, 0);
            ids.back() = rows - 1;
            std::vector<float> dst(ids.size() * k::PLE_HEAD_DIM, -91.0f);
            CHECK(!plain.gather_batch(ids.data(), 32, dst.data(), err) && !err.empty() && !plain.bytes_read() &&
                  std::all_of(dst.begin(), dst.end(), [](float v) { return v == -91.0f; }),
                  "a failed FP32 ticket reached decode");
            const auto before = t.bytes_read();
            for (int attempt = 0; attempt < 2; ++attempt) {
                bool packed = true;
                err.clear();
                CHECK(!t.gather_batch(ids.data(), 32, dst.data(), err, &packed) && !packed &&
                      !err.empty() && t.bytes_read() == before, "published a failed direct Q8 batch");
            }
        }
    }
#endif
    std::filesystem::remove(path);
}

// Time the exact reader-to-host-buffer path on a deliberately warm, bounded working set.
// This is not disk throughput or GPU speed. Recheck every raw row against the FP32 control.
int q8_transfer_time(const std::string& path) {
    k::PleTable t;
    k::PleIoOptions io;
    io.cache_rows = 4096;
    std::string err;
    if (!t.open(path, err, io) || std::strcmp(t.format(), "Q8_0") != 0 || t.rows() < 2048) {
        std::fprintf(stderr, "expected a Q8_0 table with >=2048 rows: %s\n", err.c_str());
        return 1;
    }
    constexpr size_t nr = 16384 * k::PLE_N_HEADS;
    std::mt19937 rng(19);
    std::vector<uint32_t> ids(nr);
    for (auto& id : ids) id = rng() % 2048;
    std::vector<float> out[2] = {std::vector<float>(nr * k::PLE_HEAD_DIM), std::vector<float>(nr * k::PLE_HEAD_DIM)};
    std::vector<double> us[2];
    for (int pair = 0; pair <= 10; ++pair) for (int run = 0; run < 2; ++run) {
        const int arm = (pair + run) % 2;
        bool packed = false;
        const double start = now_us();
        if (!t.gather_batch(ids.data(), 16384, out[arm].data(), err, arm ? &packed : nullptr) || packed != bool(arm)) {
            std::fprintf(stderr, "unexpected Q8 layout or gather failure: %s\n", err.c_str());
            return 1;
        }
        if (pair) us[arm].push_back(now_us() - start);
    }
    const auto& fmt = k::ple_format_info(k::PleFormat::Q8_0);
    const auto* bytes = reinterpret_cast<const uint8_t*>(out[1].data());
    for (size_t i = 0; i < nr; ++i) {
        float row[k::PLE_HEAD_DIM];
        fmt.dequant(bytes + i * fmt.row_bytes, 1.0f, row);
        if (std::memcmp(row, out[0].data() + i * k::PLE_HEAD_DIM, sizeof row)) {
            std::fprintf(stderr, "Q8 row %zu mismatch\n", i);
            return 1;
        }
    }
    for (auto& times : us) std::sort(times.begin(), times.end());
    std::printf("host only, warm 10 pairs, %zu rows checked; medians: FP32 %zu B %.1f us, Q8_0 %zu B %.1f us\n",
                nr, out[0].size() * sizeof(float), (us[0][4] + us[0][5]) / 2, nr * fmt.row_bytes, (us[1][4] + us[1][5]) / 2);
    return 0;
}

/// A table whose header does not match the file is refused with a message, never read past its end (#865): one row
/// short, one row long (a single-tensor shard must be filled exactly), and a row count that wraps the 64-bit size.
void bad_sizes_are_refused(const std::string& dir) {
    for (int i = 0; i < k::ple_format_count(); ++i) {
        const k::PleFormatInfo& f = k::ple_formats()[i];
        struct { const char* what; uint32_t rows; uint64_t claimed; } cases[] = {
            {"claims one row more than the file holds", 500, 501},
            {"claims one row less than the file holds", 500, 499},
            {"claims a row count that wraps 2^64", 8, (uint64_t) 0x4000000000000000ull / 3 * 2},
        };
        for (const auto& c : cases) {
            const std::string path = write_format_table(dir, f, c.rows, c.claimed);
            if (path.empty()) { CHECK(false, "%s: no table was written", f.name); continue; }
            for (k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
                k::PleTable t;
                std::string err;
                k::PleIoOptions io;
                io.mode = mode;
                io.cache_rows = 0;
                CHECK(!t.open(path, err, io), "%s: a table that %s was accepted", f.name, c.what);
                CHECK(!err.empty(), "%s: refused without a message (%s)", f.name, c.what);
                CHECK(!t.is_open(), "%s: left open after refusing (%s)", f.name, c.what);
            }
            std::filesystem::remove(path);
        }
    }
}

// #2622 (reported by @hotschmoe): gather_batch matched the prefetched tokens by position, so a prefetch of A..F
// gathered as D,E,F,A,B,C (or A gathered as A,A,A) issued a second ticket for rows that were already in flight.
// Every case: the bytes equal the mapped reader's, and the requested-row counter says how many rows were re-read.
void prefetched_keys_are_reused(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const std::string path = write_format_table(dir, *fmt, 4096);
    if (path.empty()) { CHECK(false, "cannot write the prefetch table"); return; }
    struct Case { const char* name; std::vector<int> pre, want; uint64_t extra_rows; };
    std::vector<int> seventeen;
    for (int i = 0; i < 17; ++i) seventeen.push_back(i);
    const std::vector<Case> cases = {
        {"ordered", {0, 1}, {0, 1}, 0},
        {"permutation", {0, 1, 2, 3, 4, 5}, {3, 4, 5, 0, 1, 2}, 0},
        {"subset", {0, 1, 2, 3, 4, 5}, {4, 1}, 0},
        {"duplicates", {0}, {0, 0, 0}, 0},
        {"duplicate prefetch", {0, 0, 1}, {0, 1}, 0},
        {"missing tail", {0, 1}, {0, 2}, 16},
        {"missing head", {0, 1}, {2, 0}, 16},
        {"mixed duplicate hits", {1, 2}, {1, 3, 1, 4, 2}, 32},
        {"no overlap", {0, 1}, {2, 3}, 32},
        {"extra prefetch", {0, 1, 2}, {1}, 0},
        {"none", {0}, {}, 0},
        {"over the window", {0, 1}, seventeen, 17u * k::PLE_N_HEADS},
        {"window overflow", seventeen, {16}, 0},
    };
    const auto keys = [](const std::vector<int>& ids) {
        std::vector<uint32_t> r;
        for (int id : ids) for (int h = 0; h < k::PLE_N_HEADS; ++h) r.push_back((uint32_t) (id * 32 + h));
        return r;
    };
    const auto requests = [](const k::PleTable& t) {
        unsigned long long n = 0;
        const std::string s = t.io_report();
        return std::sscanf(s.c_str(), "ple io: %llu rows", &n) == 1 ? (uint64_t) n : ~0ull;
    };
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    std::vector<std::vector<float>> refs(cases.size());
    {
        k::PleTable mapped;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
        for (size_t c = 0; c < cases.size(); ++c) {
            const auto r = keys(cases[c].want);
            refs[c].resize(cases[c].want.size() * tok);
            CHECK(mapped.gather_batch(r.data(), cases[c].want.size(), refs[c].data(), err), "mapped gather: %s", err.c_str());
        }
    }
    // A second issue must not replace the outstanding token, in either I/O mode.
    for (auto mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = mode;
        io.cache_rows = 0;
        const auto rows = keys({0, 1});
        std::string err;
        std::vector<float> out(tok);
        if (!t.open(path, err, io)) { CHECK(false, "open: %s", err.c_str()); return; }
        CHECK(t.issue(rows.data()), "first issue rejected");
        CHECK(!t.issue(rows.data() + k::PLE_N_HEADS), "second issue overwrote the first");
        CHECK(t.collect(out.data(), err), "first collect: %s", err.c_str());
        CHECK(std::memcmp(out.data(), refs.front().data(), tok * sizeof(float)) == 0, "first result changed");
        CHECK(t.issue(rows.data() + k::PLE_N_HEADS) && t.collect(out.data(), err), "retry: %s", err.c_str());
        CHECK(std::memcmp(out.data(), refs.front().data() + tok, tok * sizeof(float)) == 0, "retry result changed");
    }
    for (uint64_t cache : {uint64_t(0), uint64_t(256)}) for (bool worker : {false, true}) {
        for (size_t c = 0; c < cases.size(); ++c) {
            k::PleTable t;
            k::PleIoOptions io;
            io.mode = k::PleIo::Direct;
            io.cache_rows = cache;
            io.io_thread = worker;
            io.max_inflight = 8;
            io.keepalive_ms = 0;
            std::string err;
            if (!t.open(path, err, io)) { CHECK(false, "direct open: %s", err.c_str()); return; }
            const auto pr = keys(cases[c].pre), wr = keys(cases[c].want);
            // Exercise individual prefetches and grouped tickets without
            // doubling the existing cache/worker matrix.
            if (worker) t.prefetch_batch(pr.data(), cases[c].pre.size());
            else for (size_t i = 0; i < cases[c].pre.size(); ++i) t.prefetch_rows(pr.data() + i * k::PLE_N_HEADS);
            const uint64_t rq = requests(t), by = t.bytes_read();
            const float sentinel = -12345.5f;
            std::vector<float> out(refs[c].size() + 2, sentinel);
            const bool ok = t.gather_batch(wr.data(), cases[c].want.size(), out.data() + 1, err);
            CHECK(ok, "%s (cache %llu worker %d): %s", cases[c].name, (unsigned long long) cache, (int) worker, err.c_str());
            CHECK(requests(t) - rq == cases[c].extra_rows, "%s (cache %llu worker %d): %llu rows re-requested, want %llu",
                  cases[c].name, (unsigned long long) cache, (int) worker, (unsigned long long) (requests(t) - rq),
                  (unsigned long long) cases[c].extra_rows);
            CHECK(t.bytes_read() - by == cases[c].want.size() * k::PLE_N_HEADS * fmt->row_bytes, "%s: bytes_read", cases[c].name);
            CHECK(refs[c].empty() || std::memcmp(out.data() + 1, refs[c].data(), refs[c].size() * sizeof(float)) == 0,
                  "%s (cache %llu worker %d): bytes differ from the mapped reader", cases[c].name, (unsigned long long) cache, (int) worker);
            CHECK(out.front() == sentinel && out.back() == sentinel, "%s: wrote outside the output", cases[c].name);
        }
    }
    // Four distinct 16-row keys all start inside the same 4 KiB page.
    // With cache off, separate tickets cannot deduplicate across tokens.
    // A group should fetch that page only once and preserve exact decoded values.
    std::vector<uint32_t> clustered(4 * k::PLE_N_HEADS);
    for (size_t i = 0; i < clustered.size(); ++i) clustered[i] = (uint32_t) (i % 4 + i / k::PLE_N_HEADS * 4);
    std::vector<float> separate(4 * tok), grouped(4 * tok);
    for (bool batch : {false, true}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Direct;
        io.cache_rows = 0;
        io.io_thread = false;
        io.keepalive_ms = 0;
        std::string err;
        if (!t.open(path, err, io)) { CHECK(false, "clustered direct open: %s", err.c_str()); return; }
        if (batch) t.prefetch_batch(clustered.data(), 4);
        else for (size_t i = 0; i < 4; ++i) t.prefetch_rows(clustered.data() + i * k::PLE_N_HEADS);
        CHECK(t.gather_batch(clustered.data(), 4, batch ? grouped.data() : separate.data(), err), "clustered gather: %s", err.c_str());
        unsigned long long read_count = 0;
        const auto report = t.io_report();
        CHECK(std::sscanf(report.c_str(), "ple io: %*u rows, %*f%% row-cache hits, %llu SSD reads", &read_count) == 1 &&
              read_count == (batch ? 1u : 4u), "clustered read count %llu (%s)", read_count, report.c_str());
    }
    CHECK(std::memcmp(separate.data(), grouped.data(), grouped.size() * sizeof(float)) == 0, "grouped prefetch changed decoded output");
    if (g_fail == 0) std::printf("ple prefetched-key reuse (reordered, duplicated, subset), Direct vs Mmap bytes: OK\n");
}

#if defined(__linux__)
// Request the exact wire bytes independently of device replay, with
// wide-enough sentinels to catch a mistaken FP32 write into a raw slab.
void q8_verify_wire(const std::string& dir) {
    if (!k::swift_ple_geometry(strata::core::kCompiledGeometry)) return;
    const auto path = write_format_table(dir, k::ple_format_info(k::PleFormat::Q8_0), 128);
    if (path.empty()) { CHECK(false, "cannot write verify Q8 table"); return; }
    constexpr size_t rb = k::PLE_ROW_BYTES_Q8_0, heads = k::PLE_N_HEADS, max_t = 8;
    std::array<std::array<uint8_t, rb>, 128> wire;
    {
        strata::GgufFile g(path);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(g.data_start());
        for (size_t i = 0; i < wire.size(); ++i) {
            expected_row(uint32_t(i), rb, wire[i].data());
            for (size_t b = 0; b < rb; b += 34) wire[i][b + 1] &= 0x7b;
            if (i == 42) { wire[i][0] = 0; wire[i][1] = 0x7c; } // deliberately unsupported non-finite scale
            f.write(reinterpret_cast<const char*>(wire[i].data()), rb);
        }
        CHECK(f.good(), "write verify Q8 scales");
    }
    const auto* old = std::getenv("STRATA_R21_PLE_WINDOW_DEDUP");
    const std::string prior = old ? old : "";
    const bool had_old = old != nullptr;
    ::setenv("STRATA_R21_PLE_WINDOW_DEDUP", "1", 1);
    for (bool worker : {false, true}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.io_thread = worker;
        io.max_inflight = 2;
        io.cache_rows = 0;
        std::string err;
        CHECK(t.open(path, err, io) && t.verify_q8_eligible(), "verify Q8 open: %s",err.c_str());
        for (size_t n : {1u, 3u, 8u}) for (unsigned pattern : {0u, 1u, 2u}) {
            std::array<uint32_t, max_t * heads> ids;
            for (size_t i = 0; i < n * heads; ++i) ids[i] = uint32_t(i % 8 + (i / 8 % 2 ? i / heads * 11 + 48 : 0));
            if (n > 1) ids[heads + 1] = UINT32_MAX;
            if (pattern == 1) t.prefetch_batch(ids.data(), n);
            if (pattern == 2) {
                t.prefetch_rows(ids.data());
                t.prefetch_rows(ids.data() + heads * (n - 1));
            }
            std::array<uint8_t, max_t * heads * rb + 2> raw;
            raw.fill(0x5a);
            const size_t bytes = n * heads * rb;
            CHECK(t.gather_verify_q8(ids.data(), n, raw.data() + 1, bytes, err),
                  "verify Q8 gather T=%zu pattern=%u: %s", n, pattern, err.c_str());
            for (size_t i = 0; i < n * heads; ++i) {
                const auto* got = raw.data() + 1 + i * rb;
                if (ids[i] < wire.size()) CHECK(!std::memcmp(got, wire[ids[i]].data(), rb), "verify Q8 row %zu", i);
                else CHECK(std::all_of(got, got + rb, [](auto b) { return !b; }), "verify Q8 absent row %zu", i);
            }
            CHECK(raw.front() == 0x5a && raw[bytes + 1] == 0x5a, "verify Q8 overran the wire slab");
            CHECK(!t.gather_verify_q8(ids.data(), n, raw.data() + 1, bytes - 1, err), "accepted undersized Q8 slab");
        }
        std::array<uint32_t, heads> nonfinite{};
        nonfinite[0] = 42;
        std::array<uint8_t, heads * rb> rejected{};
        CHECK(!t.gather_verify_q8(nonfinite.data(), 1, rejected.data(), rejected.size(), err) &&
              err.find("non-finite") != std::string::npos, "silently published non-finite Q8 scale");
    }
    if (had_old) ::setenv("STRATA_R21_PLE_WINDOW_DEDUP", prior.c_str(), 1);
    else ::unsetenv("STRATA_R21_PLE_WINDOW_DEDUP");
    std::filesystem::remove(path);
}
#endif

#if defined(__linux__)
// Real Q8 reader, not just the planner. Exercise new slots excluded by
// the admission heuristic, a mixed physical map, and dependency-only
// slots reused by later calls without issuing empty I/O.
void incremental_q8_owners(const std::string& dir) {
    if (!k::swift_ple_geometry(strata::core::kCompiledGeometry)) return;
    const auto path = write_format_table(dir, k::ple_format_info(k::PleFormat::Q8_0), 4096);
    if (path.empty()) { CHECK(false, "cannot write Q8_0 table"); return; }
    struct Cleanup {
        const std::string& path;
        ~Cleanup() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    } cleanup{path};
    struct ScopedEnv {
        const char* name;
        const bool had;
        const std::string saved;
        ScopedEnv(const char* n, const char* value)
            : name(n), had(std::getenv(n)), saved(had ? std::getenv(n) : "") {
            if (value) ::setenv(name, value, 1);
            else ::unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) ::setenv(name, saved.c_str(), 1);
            else ::unsetenv(name);
        }
    } dedup("STRATA_R21_PLE_WINDOW_DEDUP", "1"), ram("STRATA_PLE_RAM_NOPIN", nullptr),
      cp2("STRATA_PLE_CP2_PATH", nullptr), check("STRATA_PLE_CHECK", nullptr);
    constexpr size_t heads = k::PLE_N_HEADS, count = 7;
    constexpr size_t width = heads * k::PLE_HEAD_DIM;
    static_assert(heads == 16);
    // A 16, B 16 (heuristic bypass), C 0 (A+B), D 8 new,
    // E 16 (bypass), F 0 (E+D), G 16 (bypass).
    const std::array<std::array<uint32_t, 2>, count> bases{{
        {0, 8}, {100, 108}, {0, 108}, {0, 300}, {400, 408}, {400, 300}, {900, 908}
    }};
    std::array<uint32_t, heads * count> ids, want;
    std::vector<float> actual(count * width), ref(count * width);
    k::PleTable mapped;
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    std::string err;
    CHECK(mapped.open(path, err, io), "incremental owner mmap: %s", err.c_str());
    if (!mapped.is_open()) return;
    io.mode = k::PleIo::Direct;
    io.max_inflight = 2;
    io.cache_rows = 0;
    for (bool worker : {false, true}) {
        k::PleTable table;
        io.io_thread = worker;
        CHECK(table.open(path, err, io), "incremental owner direct: %s", err.c_str());
        if (!table.is_open()) return;
        for (unsigned epoch = 0; epoch < 3; ++epoch) {
            for (size_t t = 0; t < count; ++t) for (size_t h = 0; h < heads; ++h)
                ids[t * heads + h] = epoch * 1000 + bases[t][h / 8] + uint32_t(h % 8);
            const size_t order[count]{5, 0, 3, 2, 4, 1, 6};
            for (size_t t = 0; t < count; ++t)
                std::copy_n(ids.data() + order[t] * heads, heads, want.data() + t * heads);
            for (size_t t = 0; t < count; ++t) table.prefetch_rows(ids.data() + t * heads);
            CHECK(table.gather_batch(want.data(), count, actual.data(), err), "incremental owner gather: %s", err.c_str());
            CHECK(mapped.gather_batch(want.data(), count, ref.data(), err), "incremental owner oracle: %s", err.c_str());
            CHECK(!std::memcmp(actual.data(), ref.data(), actual.size() * sizeof(float)),
                  "incremental owner gather differs (worker %d epoch %u)", int(worker), epoch);
            unsigned long long rows = 0;
            const auto report = table.io_report();
            CHECK(std::sscanf(report.c_str(), "ple io: %llu rows", &rows) == 1 && rows == (epoch + 1) * 72,
                  "incremental owner row count: %s", report.c_str());
        }
    }
}
#endif

/// #3602: the table the way the engine uses it - one PleTable shared by the prompt path (big gather_batch calls on a
/// thread of their own, as prefill's std::async does), the decode window (prefetch_rows for each token, then
/// gather_batch of the window) and the single-token gather, all at once, with a row cache that evicts all the time
/// and one in-flight slot. Every float must equal what the mapped reader returns for the same rows.
void table_is_consistent_under_concurrent_use(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = 30000;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write the concurrency table"); return; }
    k::PleTable mapped;
    {
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
    }
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    // rows that straddle a page: row r sits at (header + 90 r), the header is the GGUF's; just take every 7th and every 45th
    auto pick_rows = [&](std::mt19937& rng, size_t n) {
        std::vector<uint32_t> r(n);
        for (auto& x : r) {
            switch (rng() % 6) {
                case 0: x = rows - 1 - rng() % 8; break;
                case 1: x = rng() % 8; break;
                case 2: x = (uint32_t) (rng() % (rows / 45)) * 45u; break;
                case 3: x = 100 + rng() % 12; break;     // a hot neighbourhood
                case 4: x = rows + rng() % 3; break;     // out of range: zeros in both readers
                default: x = rng() % rows;
            }
        }
        return r;
    };
    for (uint64_t cache : {uint64_t(0), uint64_t(16), uint64_t(4096)})
    for (uint32_t inflight : {1u, 3u, 64u}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Direct;
        io.cache_rows = cache;
        io.max_inflight = inflight;
        io.io_thread = true;
        io.keepalive_ms = inflight == 3 ? 1.0 : 0;
        std::string err;
        if (!t.open(path, err, io)) { CHECK(false, "direct open: %s", err.c_str()); return; }
        std::atomic<int> bad{0};
        std::printf("  table under concurrent use: cache %llu rows, inflight %u\n", (unsigned long long) cache, inflight);
        auto same = [&](const std::vector<uint32_t>& r, size_t n_tokens, const float* got, const char* what) {
            std::vector<float> ref(n_tokens * tok);
            std::string e;
            if (!mapped.gather_batch(r.data(), n_tokens, ref.data(), e)) { ++bad; CHECK(false, "mapped reference: %s", e.c_str()); return; }
            // (equal as numbers: a row past the table's end is zero bytes in both readers, but the direct one decodes the
            // zero bytes, which can give -0.0 where the mapped one writes +0.0; the table's bytes are random, so some values are NaN:
            // those are compared by their bits)
            size_t at = 0;
            while (at < ref.size() && (ref[at] == got[at] || std::memcmp(&ref[at], &got[at], sizeof(float)) == 0)) ++at;
            if (at < ref.size()) {
                ++bad;
                CHECK(false, "%s (cache %llu, inflight %u): value %zu of %zu differs from the mapped reader (row %u of %u in range: mapped %g, direct %g)",
                      what, (unsigned long long) cache, inflight, at, ref.size(), r[at / k::PLE_HEAD_DIM], rows,
                      (double) ref[at], (double) got[at]);
            }
        };
        std::thread prompt([&] { try {   // prefill: chunks of tokens, gathered on a thread
            std::mt19937 rng(5);
            for (int i = 0; i < 12 && bad == 0; ++i) {
                static const size_t sizes[4] = {17, 300, 700, 64};
                const size_t nt = sizes[rng() % 4];
                const auto r = pick_rows(rng, nt * k::PLE_N_HEADS);
                std::vector<float> out(nt * tok, -7.0f);
                std::string e;
                if (!t.gather_batch(r.data(), nt, out.data(), e)) { ++bad; CHECK(false, "prompt gather_batch: %s", e.c_str()); return; }
                same(r, nt, out.data(), "prompt gather_batch");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "prompt thread: exception %s", e.what()); } });
        std::thread decode([&] { try {   // verify windows: prefetch each token's rows, then gather the window
            std::mt19937 rng(6);
            for (int i = 0; i < 300 && bad == 0; ++i) {
                const size_t T = 1 + rng() % 8;
                const auto r = pick_rows(rng, T * k::PLE_N_HEADS);
                for (size_t j = 0; j < T; ++j) t.prefetch_rows(r.data() + j * k::PLE_N_HEADS);
                if (rng() % 4 == 0) {   // a prefetch nobody asks for (a draft that was dropped)
                    const auto extra = pick_rows(rng, k::PLE_N_HEADS);
                    t.prefetch_rows(extra.data());
                }
                std::vector<float> out(T * tok, -7.0f);
                std::string e;
                if (!t.gather_batch(r.data(), T, out.data(), e)) { ++bad; CHECK(false, "window gather_batch: %s", e.c_str()); return; }
                same(r, T, out.data(), "window gather_batch");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "decode thread: exception %s", e.what()); } });
        std::thread single([&] { try {   // the single-token gather
            std::mt19937 rng(7);
            for (int i = 0; i < 300 && bad == 0; ++i) {
                const auto r = pick_rows(rng, k::PLE_N_HEADS);
                std::vector<float> out(tok, -7.0f);
                t.gather(r.data(), out.data());
                same(r, 1, out.data(), "gather");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "single thread: exception %s", e.what()); } });
        prompt.join();
        decode.join();
        single.join();
        t.close();
    }
    mapped.close();   // (Windows cannot delete a file that is still mapped, and remove() throws)
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    if (g_fail == 0) std::printf("ple table shared by a prompt thread, a decode window and a single gather, 9 reader configurations, vs the mapped reader: OK\n");
}

/// #6026 / #5942 / #6013: which `--ple-gguf` files are a table only (kept out of the native dense shard list) and which
/// are a model shard.  Tiny GGUF headers, no payload beyond the table's own rows.
struct FixtureTensor {
    const char* name;
    std::vector<uint64_t> shape;
    uint32_t type;
    uint64_t bytes;
    uint64_t offset_override = UINT64_MAX;
};
std::string write_fixture_gguf(const std::string& path, const char* arch, const std::vector<FixtureTensor>& ts,
                               bool split_keys = false, const double* ple_scale = nullptr) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return {};
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    const uint64_t n_kv = (arch ? 1 : 0) + (split_keys ? 3 : 0) + (ple_scale ? 2 : 0);
    std::string head = "GGUF" + le(3u, 4) + le((uint64_t) ts.size(), 8) + le(n_kv, 8);
    if (arch) head += str("general.architecture") + le(8u, 4) + str(arch);
    if (ple_scale) {
        uint64_t bits;
        std::memcpy(&bits, ple_scale, sizeof bits);
        head += str("strata.ple.format") + le(8u, 4) + str("f8_e4m3");
        head += str("strata.ple.scale") + le(12u, 4) + le(bits, 8);
    }
    if (split_keys) {   // as Unsloth's engram file and a set's own shards carry them (UINT16 = 2, INT32 = 5)
        head += str("split.no") + le(2u, 4) + le(2u, 2);
        head += str("split.count") + le(2u, 4) + le(6u, 2);
        head += str("split.tensors.count") + le(5u, 4) + le(1u, 4);
    }
    uint64_t offset = 0, end = 0;   // tensors 32-byte aligned; the file ends with the last one's bytes (the reader
    for (const FixtureTensor& t : ts) {   //  refuses a table file that is longer than its table)
        head += str(t.name) + le((uint32_t) t.shape.size(), 4);
        for (uint64_t d : t.shape) head += le(d, 8);
        head += le(t.type, 4) + le(t.offset_override == UINT64_MAX ? offset : t.offset_override, 8);
        end = offset + t.bytes;
        offset += (t.bytes + 31) / 32 * 32;
    }
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    const std::string payload((size_t) end, '\0');
    out.write(payload.data(), (std::streamsize) payload.size());
    out.close();
    return out ? path : std::string();
}

#if defined(__linux__)
struct PleTestEnv {
    const char* key;
    const bool had;
    const std::string previous;
    PleTestEnv(const char* k, const char* v)
        : key(k), had(std::getenv(k)), previous(had ? std::getenv(k) : "") {
        if (v) ::setenv(key, v, 1);
        else ::unsetenv(key);
    }
    ~PleTestEnv() {
        if (had) ::setenv(key, previous.c_str(), 1);
        else ::unsetenv(key);
    }
};

void malformed_ple_is_not_published(const std::string& dir) {
    const PleTestEnv no_cp2("STRATA_PLE_CP2_PATH", nullptr), no_strict("STRATA_STRICT_ZERO_SSD", nullptr),
                     no_nopin("STRATA_PLE_RAM_NOPIN", nullptr);
    const FixtureTensor q8{"per_layer_token_embd.weight", {k::PLE_HEAD_DIM, 2}, 8, 2*k::PLE_ROW_BYTES_Q8_0};
    const FixtureTensor good{"adjacent.weight", {256}, 0, 1024};
    auto empty = q8; empty.shape[1] = 0; empty.bytes = 0;
    auto huge = q8; huge.shape[1] = (uint64_t{1} << 32) + 1;
    auto misaligned = q8; misaligned.offset_override = 33;
    auto too_short = q8; too_short.bytes = 32;
    auto previous = good; previous.bytes = 32;
    const FixtureTensor i8{"per_layer_token_embd.weight", {k::PLE_HEAD_DIM, 2}, 24, 2*k::PLE_HEAD_DIM};
    k::PleTable table;
    std::string err;
    auto test = [&](std::vector<FixtureTensor> ts, const char* why, const double* scale = nullptr) {
        const auto path = write_fixture_gguf(dir + "/ple-r43-bad.gguf", "strata-ple", ts, false, scale);
        const auto valid = write_fixture_gguf(dir + "/ple-r43-good.gguf", "strata-ple", {good, q8});
        for (auto mode : {k::PleIo::Mmap, k::PleIo::Direct}) {
            k::PleIoOptions io;
            io.mode = mode;
            io.io_thread = false;
            io.cache_rows = 0;
            CHECK(table.open(valid, err, io), "known good PLE before refusal: %s", err.c_str());
            CHECK(!table.open(path, err, io) && !table.is_open() && !table.rows() && !table.table_bytes() &&
                  err.find(why) != std::string::npos, "expected closed PLE and %s; got %s", why, err.c_str());
            table.close();
        }
        std::filesystem::remove(path);
        std::filesystem::remove(valid);
    };
    auto volume = q8; volume.shape.push_back(2); volume.bytes *= 2;
    test({volume, good}, "shape");
    test({empty, good}, "row count");
    test({huge, good}, "row count");
    test({good, misaligned}, "alignment");
    test({too_short, good}, "overlap");
    test({previous, q8}, "overlap");
    // A recognised physical-only type is valid adjacent storage, but not an excuse
    // to skip the previous tensor when it crosses into the embedding payload.
    test({{"previous_f8", {33}, 43, 32}, q8}, "overlap");
    const auto adjacent_path = write_fixture_gguf(dir + "/ple-adjacent-f8.gguf", "strata-ple",
                                                  {{"previous_f8", {32}, 43, 32}, q8});
    {
        k::PleIoOptions io; io.mode = k::PleIo::Mmap; io.cache_rows = 0;
        CHECK(table.open(adjacent_path, err, io), "adjacent F8 wire-only tensor: %s", err.c_str());
        table.close();
    }
    std::filesystem::remove(adjacent_path);
    const double overflow = 1e250, underflow = 1e-250;
    test({i8, good}, "FP32", &overflow);
    test({i8, good}, "FP32", &underflow);

    const auto path = write_fixture_gguf(dir + "/ple-r43-policy.gguf", "strata-ple", {good, q8});
    {
        const PleTestEnv strict("STRATA_STRICT_ZERO_SSD", "1");
        k::PleIoOptions io;
        io.mode = k::PleIo::Mmap;
        CHECK(!table.open(path, err, io) && !table.is_open() && err.find("mmap") != std::string::npos,
              "strict zero-SSD accepted pageable mmap: %s", err.c_str());
        io.lock = true;
        if (table.open(path, err, io)) {
            CHECK(table.locked() && !table.unlock() && table.locked(),
                  "strict zero-SSD allowed a successful RAM lock to be downgraded");
        }
        table.close();
        if (::geteuid() != 0) {
            // Confine this deliberately impossible memlock limit to a
            // single test child, never the normal test process.
            const pid_t child = ::fork();
            if (child == 0) {
                const rlimit none{0, 0};
                if (::setrlimit(RLIMIT_MEMLOCK, &none) != 0) ::_exit(2);
                const bool opened = table.open(path, err, io);
                ::_exit(!opened && !table.is_open() && !table.rows() && err.find("RLIMIT_MEMLOCK") != std::string::npos ? 0 : 1);
            }
            int status = 0;
            CHECK(child > 0 && ::waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status),
                  "strict zero-SSD published a table despite impossible memlock");
        }
        io.mode = k::PleIo::Direct;
        const PleTestEnv nopin("STRATA_PLE_RAM_NOPIN", "1"), headroom("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB", "9999999999999999999999999");
        CHECK(!table.open(path, err, io) && !table.is_open() && err.find("headroom") != std::string::npos,
              "strict zero-SSD did not report the actual RAM refusal: %s", err.c_str());
    }
    table.close();
    std::filesystem::remove(path);
}
#endif

void ple_files_are_told_from_model_shards(const std::string& dir) {
    const uint32_t IQ4_NL = 20, Q8_0 = 8, F32 = 0;
    const uint64_t rows = 4;
    const FixtureTensor table{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, rows}, IQ4_NL, rows * k::PLE_ROW_BYTES};
    const FixtureTensor table_q8{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, rows}, Q8_0, rows * k::PLE_ROW_BYTES_Q8_0};
    const FixtureTensor proj{"blk.0.attn_qkv.weight", {32, 32}, F32, 32 * 32 * 4};
    struct Case { const char* what; const char* arch; std::vector<FixtureTensor> ts; bool split; bool table_only; const char* open_error; };
    const std::vector<Case> cases = {
        {"a tools/ple_fp8_pack.py table (architecture strata-ple)", "strata-ple", {table}, false, true, nullptr},
        {"a published PLE GGUF: the model's architecture, the one table tensor", "qwen35moe", {table}, false, true, nullptr},
        {"an Unsloth engram table: no architecture, split keys, the one Q8_0 table tensor", nullptr, {table_q8}, true, true, nullptr},
        {"a model shard that also holds the table", "qwen35moe", {table, proj}, false, false, nullptr},
        {"a model shard without the table", "qwen35moe", {proj}, false, false, nullptr},
        {"one tensor of another name", nullptr, {proj}, false, false, nullptr},
        {"the table tensor with three dimensions (table only; refused by the reader)", nullptr,
         {{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, 2, 2}, IQ4_NL, rows * k::PLE_ROW_BYTES}}, false, true,
         "unexpected shape"},
        {"the table tensor as F32 (table only; refused by the reader)", nullptr,
         {{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, rows}, F32, rows * k::PLE_HEAD_DIM * 4}}, false, true,
         "is F32, not"},
    };
    int n = 0;
    for (const Case& c : cases) {
        const std::string path = write_fixture_gguf(dir + "/ple_kind_" + std::to_string(n++) + ".gguf", c.arch, c.ts, c.split);
        CHECK(!path.empty(), "%s: not written", c.what);
        if (path.empty()) continue;
        bool table_only = false;
        try {
            strata::GgufFile g(path);
            table_only = k::ple_gguf_table_only(g);
        } catch (const std::exception& e) {
            CHECK(false, "%s: the GGUF does not parse: %s", c.what, e.what());
        }
        CHECK(table_only == c.table_only, "%s: classified as %s", c.what, table_only ? "a table only" : "a model shard");
        if (c.table_only) {   // a table-only file goes to PleTable::open: a good one opens, a bad one says why
            k::PleTable t;
            std::string err;
            k::PleIoOptions io;
            io.mode = k::PleIo::Mmap;   // (a 4-row file; the reader's checks are the same in both modes)
            const bool opened = t.open(path, err, io);
            if (c.open_error == nullptr) CHECK(opened, "%s: the table does not open: %s", c.what, err.c_str());
            else CHECK(!opened && err.find(c.open_error) != std::string::npos, "%s: open said \"%s\"", c.what, err.c_str());
        }
        std::filesystem::remove(path);
    }
    // A mixed GGUF cannot assume tensor offset zero. Mark the final Q8
    // row independently of the parser, then switch between both I/O modes.
    const auto mixed = write_fixture_gguf(dir + "/ple_offset.gguf", "qwen35moe", {proj, table_q8});
    CHECK(!mixed.empty(), "mixed PLE fixture");
    if (mixed.empty()) return;
    uint8_t raw[k::PLE_ROW_BYTES_Q8_0]{};
    raw[1] = 0x3c; raw[2] = 17;  // first block: fp16 scale 1, signed code 17
    {
        std::fstream file(mixed, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(-static_cast<std::streamoff>(sizeof raw), std::ios::end);
        file.write(reinterpret_cast<const char*>(raw), sizeof raw);
        CHECK(file.good(), "mixed PLE marker");
    }
    k::PleTable t;
    k::PleIoOptions io;
    io.cache_rows = 0;
    std::string err;
    for (auto mode : {k::PleIo::Mmap, k::PleIo::Direct, k::PleIo::Mmap}) {
        io.mode = mode;
        if (!t.open(mixed, err, io)) { CHECK(false, "mixed PLE: %s", err.c_str()); break; }
        float got[k::PLE_HEAD_DIM]{};
        t.read_row(rows - 1, got);
        CHECK(got[0] == 17.0f && t.bytes_read() == sizeof raw, "mixed PLE offset or row bytes");
    }
    t.close();
    std::filesystem::remove(mixed);
    std::printf("ple_gguf_table_only: %zu files checked\n", cases.size());
}

// Exact transfer semantics: two groups can share seven IDs without being interchangeable.
// Cover both slot reuse and a transition back to dense storage with the SAME output slab.
void q8_group_transfer(const std::string& dir) {
    if (!k::swift_ple_geometry(strata::core::kCompiledGeometry) ||
        env_flag_nonzero("STRATA_PLE_CHECK")) return;
    const auto& fmt = k::ple_format_info(k::PleFormat::Q8_0);
    const auto path = write_format_table(dir, fmt, 16384);
    k::PleIoOptions io;
    io.cache_rows = 512;
    io.max_inflight = 8;
    std::string err;
    k::PleTable table;
    if (!table.open(path, err, io)) { CHECK(false, "Q8 groups open: %s", err.c_str()); return; }
    constexpr size_t T = 4096, G = 2 * T, B = 1088;
    std::vector<float> dest(T * 2048 + 2, -1.0f);
    std::vector<uint32_t> rows(T * 16);
    size_t distinct = 123;
    bool packed = true;
    const auto requests = [&]() {
        unsigned long long n = 0;
        return std::sscanf(table.io_report().c_str(), "ple io: %llu rows", &n) == 1 ? n : ~0ull;
    };
    struct Case { unsigned groups, slots, run = 1; };
    // Exact threshold, one extra group, all unique, then all repeated in the same slab.
    // Non-contiguous first appearances cover both reused-hash and
    // larger-than-hash dictionaries. Distinct groups may share seven IDs.
    for (auto [groups, slots, run] : {Case{1024, 1024}, Case{7168, 7168}, Case{7169, 0},
                                     Case{8192, 0}, Case{2, 2}, Case{1024, 1024, 2},
                                     Case{4096, 4096, 2}, Case{2049, 2049, 3}}) {
        for (size_t i = 0; i < G; ++i) {
            uint32_t* r = rows.data() + i * 8;
            const size_t group = (i / run) % groups;
            for (unsigned j = 0; j < 7; ++j) r[j] = (group % 2) * 8 + j;
            r[7] = group ? groups + group : UINT32_MAX;
        }
        const auto before = requests();
        const uint64_t prior = table.bytes_read();
        std::fill(dest.begin(), dest.end(), -1.0f);
        CHECK(table.gather_batch(rows.data(), T, dest.data() + 1, err, &packed, nullptr, 0, false, &distinct) &&
              packed && distinct == slots, "wrong Q8 groups: %zu expected %u: %s", distinct, slots, err.c_str());
        if (g_fail) return;
        const size_t fetched = slots ? slots : G;
        CHECK(requests() - before == fetched * 8 && table.bytes_read() - prior == fetched * B, "Q8 groups reader accounting");
        const auto* data = reinterpret_cast<const uint8_t*>(dest.data() + 1);
        const size_t map = slots ? G * 4 : 0;
        CHECK(dest.front() == -1.0f && dest[1 + (map + fetched * B) / 4] == -1.0f, "Q8 groups guard overwritten");
        for (size_t i = 0; i < G && !g_fail; ++i) {
            uint32_t slot = (uint32_t) i;
            if (slots) {
                std::memcpy(&slot, data + i * 4, 4);
                CHECK(slot == (i / run) % groups, "Q8 group order: %zu -> %u", i, slot);
            }
            if (slot >= fetched) { CHECK(false, "Q8 group overrun"); return; }
            for (int j = 0; j < 8; ++j) {
                uint8_t want[136]{};
                if (rows[i * 8 + j] != UINT32_MAX) expected_row(rows[i * 8 + j], 136, want);
                CHECK(!std::memcmp(data + map + slot * B + j * 136, want, 136), "Q8 group %zu head %d", i, j);
            }
        }
    }
    CHECK(table.issue(rows.data()), "Q8 groups pending issue");
    CHECK(!table.gather_batch(rows.data(), T, dest.data(), err, &packed, nullptr, 0, false, &distinct) &&
          !packed && !distinct, "Q8 groups stale descriptor on error");
    CHECK(table.collect(dest.data(), err), "Q8 groups pending collect");
    CHECK(table.gather_batch(rows.data(), T - 1, dest.data(), err, &packed, nullptr, 0, false, &distinct) &&
          packed && !distinct, "Q8 groups short chunk");
    if (!g_fail) std::printf("  Q8 groups: exact reader 65536 -> 8192 rows, H2D payload 8912896 -> 1146880 B; dense fallback and reuse OK\n");
}

void contiguous_keys_match_ordered_oracle() {
    std::mt19937_64 rng(938);
    k::PleConsts c = k::ple_artifact_consts();
    const int64_t special[]{0, 3, -1, k::PLE_EOS_TOKEN_ID, -13, INT32_MAX, INT32_MIN, 1};
    constexpr size_t n = 4127;
    std::vector<int64_t> tokens(n);
    std::vector<uint32_t> want(n * k::PLE_N_HEADS), got(want.size() + 2, 0xcabdu);
    for (unsigned pass = 0; pass < 9; ++pass) {
        for (size_t i = 0; i < n; ++i)
            tokens[i] = i % 4 ? special[rng() % 8] : static_cast<int32_t>(rng());
        if (pass) {
            // Same object reloaded with different values. Verify unsigned
            // wrap, large/non-power-of-two moduli, offsets, and zero fallback.
            for (uint64_t& v : c.vocab) v = rng();
            c.vocab[pass] = 1;
            c.vocab[pass + 1] = 0;
            for (uint64_t& v : c.offset) v = rng();
            for (uint64_t& v : c.mult) v = rng();
        }
        const int32_t start[]{int32_t(special[pass % 8]), int32_t(special[(pass + 2) % 8])};
        int32_t older = start[0], recent = start[1];
        auto cut = [](int32_t v) { return v < 0 || v == k::PLE_EOS_TOKEN_ID; };
        for (size_t t = 0; t < n; ++t) {
            const int32_t tok = int32_t(tokens[t]);
            const auto bi = uint64_t(tok) * c.mult[0] ^
                            uint64_t(cut(recent) ? k::PLE_EOS_TOKEN_ID : recent) * c.mult[1];
            const auto tri = bi ^ uint64_t(cut(recent) || cut(older) ? k::PLE_EOS_TOKEN_ID : older) * c.mult[2];
            for (int h = 0; h < k::PLE_N_HEADS; ++h) {
                const uint64_t x = h < k::HEADS_PER_NGRAM ? bi : tri;
                want[t*k::PLE_N_HEADS+h] = uint32_t((c.vocab[h] ? x % c.vocab[h] : 0) + c.offset[h]);
            }
            older = recent;
            recent = tok;
        }
        for (size_t count : {size_t(1), size_t(255), size_t(4096), n}) {
            // Prove seed history at caller chunk boundaries, including
            // the one-token boundary where exactly one predecessor is new.
            for (size_t i = 0; i < n; i += count) {
                const int32_t prev[]{i >= 2 ? int32_t(tokens[i-2]) : start[i],
                                     i ? int32_t(tokens[i-1]) : start[1]};
                k::ngram_contiguous_rows(tokens.data()+i, std::min(n-i,count), prev, c,
                                         got.data()+1+i*k::PLE_N_HEADS);
            }
            CHECK(std::equal(want.begin(), want.end(), got.begin()+1), "ordered PLE key mismatch");
            CHECK(got.front()==0xcabdu && got.back()==0xcabdu, "ordered PLE key guard overwritten");
        }
    }
    std::printf("contiguous PLE key parity: %zu tokens, 9 configurations, 4 boundary sizes\n", n);
}

// Native verifier windows must use the same ordered hash keys, including
// independent slot groups and the sentinel boundary cases.
void verifier_ple_window_keys() {
    const k::PleConsts c = k::ple_artifact_consts();
    k::PleTable table; // unopened: no I/O, exercise the production staging call
    std::mt19937 rng(0xa861c2u);
    const std::array<int32_t, 7> sample{0, 1, k::PLE_EOS_TOKEN_ID, -1, INT32_MIN, INT32_MAX, 248319};
    for (size_t n = 1; n <= 32; ++n) for (int trial = 0; trial < 160; ++trial) {
        std::vector<int32_t> tok(n), prev(n * 2);
        for (auto& v : tok) v = sample[rng() % sample.size()];
        for (auto& v : prev) v = sample[rng() % sample.size()];
        for (const bool chained : {false, true}) for (const bool batch : {false, true}) {
            std::vector<uint32_t> want(n * k::PLE_N_HEADS), got(want.size() + 2, 0xbeefu);
            int32_t rolling[]{prev[0], prev[1]};
            for (size_t i = 0; i < n; ++i) {
                k::ngram_rows(tok.data() + i, chained ? rolling : prev.data() + 2 * i, 1, c,
                              want.data() + i * k::PLE_N_HEADS);
                rolling[0] = rolling[1];
                rolling[1] = tok[i];
            }
            table.prefetch_verify_window(tok.data(), n, prev.data(), c, got.data() + 1,
                                         chained ? k::PlePredecessors::Chained : k::PlePredecessors::PerToken, batch);
            CHECK(got.front() == 0xbeefu && got.back() == 0xbeefu &&
                  std::equal(want.begin(), want.end(), got.begin()+1), "verify PLE hash or bounds changed");
        }
    }
}

// Bit-exact 0-ULP parity for Zen 5 AVX-512 branchless FP8 E4M3 decoder and hoisted
// gather_dequant_ram_table dispatcher across all TableFormats, tail dims, and OOB rows.
void zen5_avx512_table_lookup_parity() {
    using namespace strata::ngram::zen5;
    // 1. Exhaustive 256-entry FP8 E4M3FN check (signed zeros, subnormals, NaN guards, normal range)
    //    across multiple scales and both full-vector (256) and tail-masked (19) dimensions.
    alignas(64) uint8_t all_fp8[256];
    for (uint32_t i = 0; i < 256u; ++i) all_fp8[i] = static_cast<uint8_t>(i);
    for (float sc : {1.0f, -0.75f, 0.0f, 3.5f}) {
        for (uint32_t dim : {256u, 19u, 1u, 160u}) {
            TableDesc d{};
            d.base = all_fp8;
            d.n_rows = 256u / dim;
            d.row_dim = dim;
            d.row_bytes = dim;
            d.format = TableFormat::F8_E4M3;
            d.table_scale = sc;
            const size_t n_req = static_cast<size_t>(d.n_rows) + 1u;  // +1 OOB row
            std::vector<uint32_t> ids(n_req);
            for (size_t i = 0; i < n_req; ++i) ids[i] = static_cast<uint32_t>(i);
            std::vector<float> ref(n_req * dim, -1.0f), got(n_req * dim, -2.0f);
            gather_dequant_ram_table(d, ids.data(), n_req, ref.data(), true, 4u);
            gather_dequant_ram_table(d, ids.data(), n_req, got.data(), false, 4u);
            const ParityResult pr = compare_bit_exact(ref.data(), got.data(), ref.size());
            CHECK(pr.bit_exact, "zen5 FP8 E4M3 parity failed (dim=%u scale=%g first_bad=%zu max_ulp=%u)",
                  dim, (double) sc, pr.first_bad_idx, pr.max_ulp_diff);
        }
    }
    // 2. All TableFormats through hoisted gather_dequant_ram_table (including OOB and non-unit post-scale)
    struct FmtCase { TableFormat fmt; uint32_t dim; uint32_t rb; float scale; };
    const FmtCase cases[] = {
        {TableFormat::IQ4_NL,        160u,  90u, 1.0f},
        {TableFormat::IQ4_NL,        160u,  90u, 0.5f},
        {TableFormat::Q4_0,          160u,  90u, 1.0f},
        {TableFormat::Q5_0,          160u, 110u, 1.0f},
        {TableFormat::Q5_1,          160u, 120u, 1.0f},
        {TableFormat::Q8_0,          160u, 170u, 1.0f},
        {TableFormat::F8_E4M3,       160u, 160u, 0.75f},
        {TableFormat::ENGRAM_I8_F32,  96u, 100u, 1.0f},
        {TableFormat::BF16,          160u, 320u, 1.0f},
        {TableFormat::BF16,           19u,  38u, 1.25f},
    };
    std::mt19937 rng(0x5EED512u);
    for (const FmtCase& c : cases) {
        constexpr uint32_t kRows = 24;
        std::vector<uint8_t> table(static_cast<size_t>(kRows) * c.rb);
        for (uint8_t& b : table) b = static_cast<uint8_t>(rng() & 0xFFu);
        // Keep fp16/f32 scales finite so NaN payload differences never obscure parity checks
        for (uint32_t r = 0; r < kRows; ++r) {
            uint8_t* row = table.data() + static_cast<size_t>(r) * c.rb;
            if (c.fmt == TableFormat::ENGRAM_I8_F32) {
                const float s = (r % 2 == 0 ? 1.0f : -1.0f) * (0.125f + 0.03125f * static_cast<float>(r));
                std::memcpy(row, &s, 4);
            } else if (c.fmt == TableFormat::BF16) {
                for (uint32_t j = 0; j < c.dim; ++j) row[j * 2 + 1] &= 0x7Bu;
            } else if (c.fmt != TableFormat::F8_E4M3) {
                const uint32_t blk_b = c.rb / (c.dim / 32u);
                for (uint32_t b = 0; b < c.dim / 32u; ++b) {
                    row[b * blk_b + 1] &= 0x7Bu;
                    if (c.fmt == TableFormat::Q5_1) row[b * blk_b + 3] &= 0x7Bu;
                }
            }
        }
        TableDesc d{};
        d.base = table.data();
        d.n_rows = kRows;
        d.row_dim = c.dim;
        d.row_bytes = c.rb;
        d.format = c.fmt;
        d.table_scale = c.scale;
        std::vector<uint32_t> ids = {0, 7, kRows - 1, kRows, 3, 15, 2, 19, kRows + 5, 1, 11, 23, 4, 8, 12, 16, 20, 6};
        std::vector<float> ref(ids.size() * c.dim, -3.0f), got(ids.size() * c.dim, -4.0f);
        gather_dequant_ram_table(d, ids.data(), ids.size(), ref.data(), true, 8u);
        gather_dequant_ram_table(d, ids.data(), ids.size(), got.data(), false, 8u);
        const ParityResult pr = compare_bit_exact(ref.data(), got.data(), ref.size());
        CHECK(pr.bit_exact, "zen5 gather_dequant parity failed (fmt=%u dim=%u first_bad=%zu max_ulp=%u)",
              static_cast<unsigned>(c.fmt), c.dim, pr.first_bad_idx, pr.max_ulp_diff);
    }
    if (g_fail == 0) std::printf("zen5 AVX-512 FP8 E4M3 & hoisted gather_dequant bit-exact parity: OK\n");
}

void all_formats_round_trip(const std::string& dir) {
    format_round_trip(dir, k::ple_format_info(k::PleFormat::Q8_0), 512, 1);
    format_round_trip(dir, k::ple_format_info(k::PleFormat::BF16), 512, 2);
    zen5_avx512_table_lookup_parity();
    contiguous_keys_match_ordered_oracle();
    verifier_ple_window_keys();
    ple_files_are_told_from_model_shards(dir);     // #6026: which --ple-gguf files stay out of the dense shard list
    bf16_widening_is_exact();                      // BF16's own claim: a shift, exact for every pattern
    bad_sizes_are_refused(dir);
    q8_group_transfer(dir);
    prefetched_keys_are_reused(dir);
    table_is_consistent_under_concurrent_use(dir);
    CHECK(k::ple_format_count() > 0, "no formats");
    for (int i = 0; i < k::ple_format_count(); ++i) {
        const k::PleFormatInfo& f = k::ple_formats()[i];
        CHECK((int) f.id == i, "%s: the table is not in PleFormat order", f.name);
        // NVFP4 and F8_E4M3 are both I8 bytes: the type finds the FP8 entry, `strata.ple.format` picks NVFP4 in PleTable::open
        const k::PleFormatInfo* want = f.id == k::PleFormat::NVFP4 ? &k::ple_format_info(k::PleFormat::F8_E4M3) : &f;
        CHECK(k::ple_format_for_type(f.gguf_type) == want, "%s: type lookup", f.name);
        format_round_trip(dir, f, 2000);
    }
    CHECK(k::ple_format_for_type("Q6_K") == nullptr, "Q6_K must not be a PLE format");
    if (g_fail == 0) {
        std::printf("ple formats, both readers vs their dequantizers:");
        for (int i = 0; i < k::ple_format_count(); ++i) std::printf(" %s", k::ple_formats()[i].name);
        std::printf(": OK\n");
    }
}

// row_bytes: ng::ROW_BYTES (90, IQ4_NL) is the production default; 110 (#296, OrcaRouter's Q5_0 PLE rows) is
// run too, through the exact same generic row_bytes path -- nothing here is IQ4_NL-specific, so a second row
// size run here is the correctness evidence for lifting ngram.cpp's "Q5_0 PLE requires --ple-io mmap" refusal.
int selftest(const std::string& dir, uint32_t rb) {
    const uint32_t N = 500000;                          // 45 MB: large enough for thousands of distinct pages
    const std::string path = dir + "/ple_reader_selftest_" + std::to_string(rb) + ".bin";
    if (!make_table(path, N, rb)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; }
    std::mt19937 rng(7);
    for (bool thr : {false, true})
    for (uint64_t cache : {0ull, 4096ull}) {
        for (uint32_t inflight : {1u, 8u, 64u}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path, HEADER, N, inflight, cache, err, thr, rb), "open: %s", err.c_str());
            // decode-shaped tickets: 16 random rows
            for (int t = 0; t < 200; ++t) {
                std::vector<uint32_t> rows(16);
                for (auto& r : rows) r = rng() % N;
                check_rows(rd, rows, N, rb, "decode");
            }
            // rows that straddle a 4 KiB boundary: byte offset of row r is HEADER + rb * r
            std::vector<uint32_t> straddle;
            for (uint32_t r = 0; r < N && straddle.size() < 64; ++r) {
                const uint64_t a = HEADER + (uint64_t) r * rb;
                if (a / 4096 != (a + rb - 1) / 4096) straddle.push_back(r);
            }
            check_rows(rd, straddle, N, rb, "straddle");
            // duplicates, neighbours on one page, the first and last rows, and out-of-range rows
            check_rows(rd, {5, 5, 6, 7, 5, 0, N - 1, N, 0xFFFFFFFFu, 44, 45}, N, rb, "dedup/edges");
            if (cache == 0) {
#if defined(__linux__)
                // Both fixture widths straddle the first boundary (HEADER=192).
                // A complete page 1 can join page 0, but a use spanning pages 1-2
                // cannot: that would overflow a two-page slot. Exercise both planners.
                // The Linux Direct reader always merges legal two-page runs.
                // Illegal third pages and gaps must still produce two reads.
                const uint32_t p1 = (uint32_t) ((ng::PAGE - HEADER + rb - 1) / rb);
                const uint32_t p2 = (uint32_t) ((2 * ng::PAGE - HEADER + rb - 1) / rb);
                auto check_reads = [&](std::vector<uint32_t> rows, uint64_t expected) {
                    const uint64_t before = rd.snapshot().reads;
                    check_coalescing(rd, rows, N, rb, "page pair");
                    CHECK(rd.snapshot().reads - before == expected, "page pair: expected %llu reads",
                          (unsigned long long) expected);
                };
                check_reads({p1, 0, p1, N}, 1);
                check_reads({p1, p1 - 1}, 1);
                check_reads({0, p2 - 1}, 2);
                check_reads({0, p2}, 2);
                std::vector<uint32_t> dense(65, p1);
                dense[5] = 0;
                check_reads(dense, 1);
#endif
                // batch sizes around the small-buffer bound (64), empty, one, and well above it; each shape twice, big and
                // small alternating so the reusable overflow vector is reused at a smaller size too
                for (size_t n : {(size_t) 0, (size_t) 1, (size_t) 2, (size_t) 15, (size_t) 16, (size_t) 63, (size_t) 64,
                                 (size_t) 65, (size_t) 66, (size_t) 127, (size_t) 128, (size_t) 129, (size_t) 1000, (size_t) 4096,
                                 (size_t) 65, (size_t) 1, (size_t) 300}) {
                    std::vector<uint32_t> rows(n);
                    for (auto& r : rows) r = rng() % N;
                    check_coalescing(rd, rows, N, rb, "random");
                    for (auto& r : rows) r = 1000 + rng() % 200;           // ~200 rows of a few dozen pages: many shared
                    check_coalescing(rd, rows, N, rb, "clustered");
                    for (auto& r : rows) r = 77;                           // one row n times
                    check_coalescing(rd, rows, N, rb, "one row");
                    for (size_t i = 0; i < n; ++i) rows[i] = (uint32_t) (n - 1 - i) * 3;   // descending: the sort reorders them
                    check_coalescing(rd, rows, N, rb, "descending");
                    for (size_t i = 0; i < n; ++i) rows[i] = (i % 5 == 0) ? N + (uint32_t) i : (uint32_t) (i / 2) * 7;   // out of range among misses
                    check_coalescing(rd, rows, N, rb, "out of range mix");
                }
                std::vector<uint32_t> straddle_dup;                        // rows that cross a page, each twice, interleaved
                for (uint32_t r = 0; r < N && straddle_dup.size() < 140; ++r) {
                    const uint64_t at = HEADER + (uint64_t) r * rb;
                    if (at / 4096 != (at + rb - 1) / 4096) { straddle_dup.push_back(r); straddle_dup.push_back(r); }
                }
                check_coalescing(rd, straddle_dup, N, rb, "straddle twice");
            }
            // a prefill-shaped ticket much larger than the in-flight window
            std::vector<uint32_t> bulk(20000);
            for (auto& r : bulk) r = rng() % N;
            check_rows(rd, bulk, N, rb, "bulk");
            // two tickets in flight at once, collected in reverse order
            std::vector<uint32_t> a(16), b(16);
            for (auto& r : a) r = rng() % N;
            for (auto& r : b) r = rng() % N;
            std::vector<uint8_t> oa(16 * rb), ob(16 * rb);
            const auto ta = rd.issue(a.data(), 16, oa.data());
            const auto tb = rd.issue(b.data(), 16, ob.data());
            CHECK(rd.collect(tb, err) && rd.collect(ta, err), "two tickets: %s", err.c_str());
            std::vector<uint8_t> want(rb);
            for (int i = 0; i < 16; ++i) {
                expected_row(a[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &oa[i * rb], rb), "ticket a row %d", i);
                expected_row(b[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &ob[i * rb], rb), "ticket b row %d", i);
            }
            if (cache > 0) CHECK(rd.stats().cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }
    // #4682: every row read that completes is a beat for the serve watchdog (a slow drive that still answers is not a stopped engine)
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const uint64_t b0 = strata::core::progress().beats.load();
        check_rows(rd, rows, N, rb, "beats");
        CHECK(strata::core::progress().beats.load() > b0, "no progress beat from 16 completed table reads (threaded %d)", (int) thr);
    }
    // fault injection: a 3 ms delay must be observed, and must not change the bytes
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        rd.set_injected_delay_us(3000);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const double t0 = now_us();
        check_rows(rd, rows, N, rb, "delayed");
        CHECK(now_us() - t0 >= 3000, "injected delay not observed (%.0f us)", now_us() - t0);
        CHECK(rd.stats().late_injected > 0, "no read was held back");
    }
    // keep-alive: while rows are asked for, a page goes out after `period` without a read; it stops once the
    // window after the last issue has passed, starts again with the next issue (even one the row cache serves),
    // and never shows up as a row read or changes a row
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 4096, err, true, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 0.5);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, first ticket");
        const uint64_t reads0 = rd.snapshot().reads;
        const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        nap(300);
        const uint64_t k1 = rd.snapshot().keepalive_reads;
        CHECK(k1 >= 8 && k1 <= 20, "keep-alive: %llu reads in 300 ms at a 20 ms period", (unsigned long long) k1);
        CHECK(rd.snapshot().reads == reads0, "keep-alive reads were counted as row reads");
        nap(600);                                          // the 0.5 s window has passed
        const uint64_t k2 = rd.snapshot().keepalive_reads;
        nap(300);
        const uint64_t k3 = rd.snapshot().keepalive_reads;
        CHECK(k3 == k2, "keep-alive went on after the window (%llu -> %llu)", (unsigned long long) k2,
              (unsigned long long) k3);
        CHECK(k2 <= k1 + 20, "keep-alive: %llu reads by the end of a 0.5 s window", (unsigned long long) k2);
        check_rows(rd, rows, N, rb, "keep-alive, cached ticket");   // the row cache serves all 16: no row read
        CHECK(rd.snapshot().reads == reads0, "cached rows were read again");
        nap(200);
        CHECK(rd.snapshot().keepalive_reads >= k3 + 5, "the keep-alive did not start again (%llu -> %llu)",
              (unsigned long long) k3, (unsigned long long) rd.snapshot().keepalive_reads);
        std::vector<uint32_t> more(2000);
        for (auto& r : more) r = rng() % N;
        check_rows(rd, more, N, rb, "keep-alive, rows afterwards");
        rd.set_keepalive(0, 0.5);                           // off
        const uint64_t k4 = rd.snapshot().keepalive_reads;
        nap(200);
        CHECK(rd.snapshot().keepalive_reads <= k4 + 1, "keep-alive went on after it was turned off");
        rd.reset_stats();
        CHECK(rd.snapshot().keepalive_reads == 0 && rd.snapshot().keepalive_us_max == 0, "reset_stats kept keep-alive counts");
    }
    {   // the caller's thread does the reads: no worker, so no keep-alive
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, false, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 1.0);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, caller thread");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(rd.snapshot().keepalive_reads == 0, "keep-alive without the worker thread");
    }
#if defined(__linux__)
    // Verify RAM_NOPIN cached-at-open prefetch toggle (OFF vs ON with lookahead=4) produces bit-exact rows.
    for (const char* overlap : {"0", "1"}) {
        const PleTestEnv nopin("STRATA_PLE_RAM_NOPIN", "1"),
                         pref("STRATA_PLE_PREFETCH_OVERLAP", overlap),
                         ahead("STRATA_PLE_PREFETCH_LOOKAHEAD", "4");
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, false, rb), "ram_nopin open (overlap=%s): %s", overlap, err.c_str());
        if (rd.has_ram_table()) {
            std::vector<uint32_t> batch(64);
            for (auto& r : batch) r = rng() % N;
            batch[7] = N + 3;  // out-of-range row must zero-fill
            check_rows(rd, batch, N, rb, "ram_nopin prefetch");
        }
    }
#endif
    std::filesystem::remove(path);
    std::printf("ple_reader selftest (row_bytes=%u): %s\n", rb, g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

int real(const std::string& gguf, int n_random, const std::string& tokens_path, uint32_t inflight, bool direct_first,
         bool direct_only, bool sync_submit) {
    k::PleTable mm, direct;
    std::string err;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    k::PleIoOptions dopt;
    dopt.cache_rows = 0;                               // measure the SSD, not the cache
    dopt.max_inflight = inflight;
    dopt.io_thread = !sync_submit;
    // `--direct-only` measures the direct path with NO mapping of the file alive anywhere in the process: a
    // live section on the same file forces the file system to keep cached and non-cached views coherent.
    if (!direct_only && !mm.open(gguf, err, mo)) { std::fprintf(stderr, "mmap open: %s\n", err.c_str()); return 2; }
    if (!direct.open(gguf, err, dopt)) { std::fprintf(stderr, "direct open: %s\n", err.c_str()); return 2; }
    std::vector<std::vector<uint32_t>> tickets;
    std::mt19937_64 rng(11);
    for (int t = 0; t < n_random / 16; ++t) {
        std::vector<uint32_t> r(16);
        for (auto& x : r) x = (uint32_t) (rng() % direct.rows());
        tickets.push_back(r);
    }
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const k::PleConsts C = k::ple_artifact_consts();
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            std::vector<uint32_t> r(16);
            k::ngram_rows(&ids[i], prev, 1, C, r.data());
            tickets.push_back(r);
        }
    }
    std::vector<float> a(k::NG_N_EMBD), b(k::NG_N_EMBD);
    double t_mm = 0, t_dir = 0, t_issue = 0;
    for (const auto& r : tickets) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool do_direct = (pass == 0) == direct_first;
            const double t0 = now_us();
            if (!do_direct) {
                if (direct_only) continue;
                mm.gather(r.data(), a.data());
                t_mm += now_us() - t0;
            } else {
                const double ti = now_us();
                const bool issued = direct.issue(r.data());
                t_issue += now_us() - ti;
                if (!issued || !direct.collect(b.data(), err)) {
                    std::fprintf(stderr, "direct: %s\n", err.c_str());
                    return 1;
                }
                t_dir += now_us() - t0;
            }
        }
        if (!direct_only)
            CHECK(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), "token rows differ between mmap and direct");
    }
    std::printf("tokens %zu: mmap %.1f us/token, direct %.1f us/token (issue on this thread %.1f us)\n%s\n",
                tickets.size(), t_mm / (double) tickets.size(), t_dir / (double) tickets.size(),
                t_issue / (double) tickets.size(), direct.io_report().c_str());
    std::printf("ple_reader real-table check: %s\n", g_fail ? "FAILED" : "OK (bit-identical)");
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // (progress lines survive a crash)
    std::string gguf, dir = std::filesystem::temp_directory_path().string(), tokens;
    int rows = 20000;
    uint32_t inflight = 64;
    bool direct_first = false;
    bool direct_only = false;
    bool sync_submit = false;
    bool self = false, refault_only = false;
    std::string transfer_path;
    std::string make_path, make_fmt, ram_path;   // --make-table PATH FORMAT (uses --rows), --ram-time PATH
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") self = true;
#if defined(__linux__) && defined(__GLIBC__)
        else if (a == "--refault-check") refault_only = true;
#endif
        else if (a == "--q8-transfer-time" && i + 1 < argc) transfer_path = argv[++i];
        else if (a == "--make-table" && i + 2 < argc) { make_path = argv[i + 1]; make_fmt = argv[i + 2]; i += 2; }
        else if (a == "--ram-time" && i + 1 < argc) ram_path = argv[++i];
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
        else if (a == "--inflight" && i + 1 < argc) inflight = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--direct-first") direct_first = true;
        else if (a == "--direct-only") direct_only = true;
        else if (a == "--sync") sync_submit = true;
        else { std::fprintf(stderr, "usage: ple_reader_test --selftest [--dir D] | --q8-transfer-time FILE | --gguf SHARD2 [--rows N] [--tokens F]\n"); return 2; }
    }
#if defined(__linux__) && defined(__GLIBC__)
    if (refault_only) { refault_advice_after_denied_lock(dir); return g_fail ? 1 : 0; }
#else
    (void)refault_only;
#endif
    if (!transfer_path.empty()) return q8_transfer_time(transfer_path);
    if (self) {
        // ng::ROW_BYTES (90, IQ4_NL, production default) and 110 (#296, OrcaRouter's Q5_0 PLE rows) through the
        // same generic row_bytes path -- see the comment on selftest().
#if defined(__linux__)
        // Run the memlock-limit child before any test starts the
        // process-wide gather worker team.
#if defined(__GLIBC__)
        refault_advice_after_denied_lock(dir);
#endif
        malformed_ple_is_not_published(dir);
#endif
        all_formats_round_trip(dir);               // every format of k::ple_formats(), both readers, vs its dequantizer
#if defined(__linux__)
        incremental_q8_owners(dir);
        q8_verify_wire(dir);
#endif
        if (g_fail != 0) return 1;
        const int r90 = selftest(dir, ng::ROW_BYTES);
        const int r110 = selftest(dir, 110);
        return r90 != 0 ? r90 : r110;
    }
    if (!make_path.empty()) {                      // a big synthetic table, for timing --ple-io ram's fault-in
        for (int i = 0; i < k::ple_format_count(); ++i) {
            const k::PleFormatInfo& f = k::ple_formats()[i];
            if (make_fmt != f.name) continue;
            const std::string tmp = write_format_table(std::filesystem::path(make_path).parent_path().string(), f, (uint32_t) rows);
            if (tmp.empty()) return 1;
            std::filesystem::rename(tmp, make_path);
            std::printf("wrote %s: %s, %d rows, %.2f GiB\n", make_path.c_str(), f.name, rows,
                        (double) rows * f.row_bytes / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }
        std::fprintf(stderr, "unknown format %s\n", make_fmt.c_str());
        return 2;
    }
    if (!ram_path.empty()) {                       // open mapped and locked (--ple-io ram): the seconds it takes
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Mmap;
        io.lock = true;
        std::string err;
        const double t0 = now_us();
        const bool ok = t.open(ram_path, err, io);
        std::printf("ram open: %s, format %s, locked %d, %.2f s\n", ok ? "ok" : err.c_str(), ok ? t.format() : "-", ok && t.locked(),
                    (now_us() - t0) / 1e6);
        return ok ? 0 : 1;
    }
    if (!gguf.empty()) return real(gguf, rows, tokens, inflight, direct_first, direct_only, sync_submit);
    std::fprintf(stderr, "nothing to do\n");
    return 2;
}
