// src/ngram/ple_reader.cpp - see include/strata/ngram/ple_reader.hpp.
#include "strata/ngram/ple_reader.hpp"
#include "strata/ngram/ple_job_order.hpp"
#include "strata/ngram/ple_retired_pages.hpp"
#include "strata/ngram/ple_flight_join.hpp"
#include "strata/ngram/ple_keepalive.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/cgroup_mem.hpp"
#include "strata/core/progress.hpp"   // #4682: a completed table read is progress for the serve watchdog
#include "strata/core/rdna3_gfx1101_v0238_adapt.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <utility>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>
#include <memory>
#include <new>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define STRATA_PLE_X86 1
#include <immintrin.h>
#if !defined(_MSC_VER)
#include <cpuid.h>
#endif
#else
#define STRATA_PLE_X86 0
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    const double qc = std::isfinite(q) ? std::clamp(q, 0.0, 1.0) : 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (qc * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr uint32_t COMPACT_MAX_ROWS = 1u << 20;
constexpr size_t LOOKAHEAD_BYTES = 8u << 20;
constexpr size_t LOOKAHEAD_MIN_HITS = 4096;

inline bool env_flag_eq1(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool env_flag_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}

inline uint32_t ctz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctz(mask));
#else
    uint32_t w = 0;
    while (((mask >> w) & 1u) == 0u) ++w;
    return w;
#endif
}

bool ple_prefetch_overlap_on() {
    return true;
}

size_t ple_prefetch_lookahead() {
    size_t val = 8;
    if (const char* v = std::getenv("STRATA_PLE_PREFETCH_LOOKAHEAD");
        v != nullptr && v[0] >= '0' && v[0] <= '9') {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(v, &end, 10);
        if (errno == 0 && end != v && *end == '\0') {
            if (parsed < 1) val = 1;
            else if (parsed > 32) val = 32;
            else val = static_cast<size_t>(parsed);
        }
    }
    return val;
}

template <int Locality>
inline void prefetch_row_lines_hint(const uint8_t* p, uint32_t rb) noexcept {
    if (p == nullptr || rb == 0u) return;
    const size_t nbytes = static_cast<size_t>(rb);
#if STRATA_PLE_X86
    constexpr auto hint = (Locality >= 3) ? _MM_HINT_T0 : _MM_HINT_T1;
    for (size_t off = 0; off < nbytes; off += 64u)
        _mm_prefetch(reinterpret_cast<const char*>(p + off), hint);
    _mm_prefetch(reinterpret_cast<const char*>(p + nbytes - 1u), hint);
#elif defined(__GNUC__) || defined(__clang__)
    for (size_t off = 0; off < nbytes; off += 64u) __builtin_prefetch(p + off, 0, Locality);
    __builtin_prefetch(p + nbytes - 1u, 0, Locality);
#else
    (void) nbytes;
#endif
}

inline void prefetch_row_lines(const uint8_t* p, uint32_t rb) noexcept {
    prefetch_row_lines_hint<3>(p, rb);
}

inline void prefetch_row_lines_l2(const uint8_t* p, uint32_t rb) noexcept {
    prefetch_row_lines_hint<2>(p, rb);
}

#if STRATA_PLE_X86 && (defined(__GNUC__) || defined(__clang__))
struct PleSimdCaps {
    bool avx2 = false;
    bool avx512vl = false;
};

inline const PleSimdCaps& ple_simd_caps() noexcept {
    static const PleSimdCaps caps = [] {
        PleSimdCaps c{};
        const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
        if (max_leaf < 7u) return c;
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count(1, 0, eax, ebx, ecx, edx);
        if ((ecx & (1u << 27)) == 0u) return c;  // OSXSAVE
        uint32_t xlo = 0, xhi = 0;
        __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        const uint64_t xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
        const bool os_ymm = (xcr0 & 0x06ull) == 0x06ull;
        const bool os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        c.avx2 = os_ymm && ((ebx & (1u << 5)) != 0u);
        c.avx512vl = os_zmm && ((ebx & (1u << 16)) != 0u) && ((ebx & (1u << 31)) != 0u);
        return c;
    }();
    return caps;
}

__attribute__((target("avx512f,avx512vl")))
inline uint32_t rowcache_match_mask_avx512(const uint32_t* base_keys, uint32_t needle) noexcept {
    const __m256i vkeys = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_keys));
    const __m256i vneed = _mm256_set1_epi32(static_cast<int>(needle));
    return static_cast<uint32_t>(_mm256_cmpeq_epi32_mask(vkeys, vneed));
}

__attribute__((target("avx2")))
inline uint32_t rowcache_match_mask_avx2(const uint32_t* base_keys, uint32_t needle) noexcept {
    const __m256i vkeys = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_keys));
    const __m256i vneed = _mm256_set1_epi32(static_cast<int>(needle));
    const __m256i cmp = _mm256_cmpeq_epi32(vkeys, vneed);
    return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(cmp)));
}
#endif

// Non-pinned RAM allocation (VirtualAlloc without VirtualLock on Windows to avoid
// ERROR_WORKING_SET_QUOTA 1453 on 32 GB hosts; 2 MiB-aligned + MADV_HUGEPAGE + MADV_RANDOM
// on Linux; std::malloc on other POSIX). Zero SSD wear.
uint8_t* alloc_nopin_ram(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return static_cast<uint8_t*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes),
                                              MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#elif defined(__linux__)
    constexpr size_t kHugeAlign = 2ULL << 20;
    const bool can_round = (bytes <= (std::numeric_limits<size_t>::max)() - (kHugeAlign - 1u));
    const size_t rounded = can_round ? ((bytes + kHugeAlign - 1u) & ~(kHugeAlign - 1u)) : bytes;
    void* p = nullptr;
    if (can_round && posix_memalign(&p, kHugeAlign, rounded) == 0 && p != nullptr) {
#ifdef MADV_HUGEPAGE
        (void) ::madvise(p, rounded, MADV_HUGEPAGE);
#endif
#ifdef MADV_RANDOM
        (void) ::madvise(p, rounded, MADV_RANDOM);
#endif
        return static_cast<uint8_t*>(p);
    }
    return static_cast<uint8_t*>(std::malloc(bytes));
#else
    return static_cast<uint8_t*>(std::malloc(bytes));
#endif
}

void free_nopin_ram(uint8_t* ptr) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    std::free(ptr);
#endif
}

// Admission for both raw and compressed resident tables: do not count
// host MemAvailable in excess of the cgroup's available room.
bool resident_ram_fits(uint64_t bytes, std::string& reason) {
    uint64_t headroom = 2ull << 30;
    bool headroom_overridden = false;
    if (const char* env = std::getenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB"); env && *env) {
        errno = 0;
        char* end = nullptr;
        const long long mib = std::strtoll(env, &end, 10);
        if (end != env && !*end && mib >= 0 && (errno == 0 || errno == ERANGE)) {
            const uint64_t max = (std::numeric_limits<uint64_t>::max)();
            headroom = uint64_t(mib) >= (max >> 20) ? max : uint64_t(mib) << 20;
            headroom_overridden = true;
        }
    }
    uint64_t available = (std::numeric_limits<uint64_t>::max)();
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms))
        available = std::min<uint64_t>(ms.ullAvailPhys, ms.ullAvailPageFile);
#elif defined(__linux__)
    if (std::ifstream meminfo("/proc/meminfo"); meminfo) {
        std::string line;
        while (std::getline(meminfo, line)) {
            unsigned long long kib = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kib) == 1 && kib <= (available >> 10)) {
                available = uint64_t(kib) << 10;
                break;
            }
        }
    }
    const auto room = strata::platform::cgroup_mem::probe_cgroup_room(0);
    // Even tiny quotas count, regardless of 'limited' classification.
    available = std::min(available, room.available_bytes);
#endif
    if (bytes <= available && headroom <= available - bytes) {
        if (headroom_overridden) return true;
        if (!strata::core::rdna3_v0238::rdna23_keep_ple_direct(available, bytes, 0ull)) return true;
        char msg[192];
        std::snprintf(msg, sizeof msg,
                      "%.2f GiB table rejected by rdna23_keep_ple_direct (avail %.2f GiB, preserving >=14 GiB headroom)",
                      double(bytes) / 1073741824.0, double(available) / 1073741824.0);
        reason = msg;
        return false;
    }
    char msg[192];
    std::snprintf(msg, sizeof msg, "%.2f GiB table exceeds available RAM/commit (%.2f GiB) after %.2f GiB headroom",
                  double(bytes) / 1073741824.0, double(available) / 1073741824.0, double(headroom) / 1073741824.0);
    reason = msg;
    return false;
}

#ifdef __linux__
struct ScopedRoFd {
    int fd = -1;
    explicit ScopedRoFd(int f = -1) noexcept : fd(f) {}
    ~ScopedRoFd() { reset(); }
    void reset(int f = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = f;
    }
    ScopedRoFd(const ScopedRoFd&) = delete;
    ScopedRoFd& operator=(const ScopedRoFd&) = delete;
};

bool open_ro_fd(const char* path, ScopedRoFd& out_fd, uint64_t& out_size) noexcept {
    if (path == nullptr || path[0] == '\0') return false;
    int fd = -1;
    do {
        fd = ::open(path, O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return false;
    }
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    out_fd.reset(fd);
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

bool pread_exact(int fd, uint64_t offset, uint64_t total_bytes, uint8_t* dst) noexcept {
    if (total_bytes == 0) return true;
    if (fd < 0 || dst == nullptr) return false;
    constexpr uint64_t kMaxOff = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (offset > kMaxOff || total_bytes > kMaxOff - offset) return false;
    constexpr size_t kChunk = 4u * 1024u * 1024u;
    uint64_t done = 0;
    while (done < total_bytes) {
        const size_t step = static_cast<size_t>(std::min<uint64_t>(kChunk, total_bytes - done));
        ssize_t n = 0;
        do {
            n = ::pread(fd, dst + done, step, static_cast<off_t>(offset + done));
        } while (n < 0 && errno == EINTR);
        if (n <= 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

// tools/convert_ple_to_cp2.py writes this beside a converted per_layer_token_embd.weight.
// Check *local file identity*, not sampled rows. Full SHA-256 verification is offline
// (--verify), so opening a resident CP2 table never rereads the entire Q8_0 source.
using FileStamp = std::array<uint64_t, 5>;
struct Cp2Binding {
    char magic[8];
    FileStamp source, packed;
    uint64_t offset, rows, dim, type;
    std::array<uint8_t, 32> source_hash, packed_hash;
};
static_assert(sizeof(Cp2Binding) == 184);

FileStamp file_stamp(const struct stat& st) {
    auto ns = [](timespec ts) { return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec); };
    return {uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size), ns(st.st_mtim), ns(st.st_ctim)};
}

bool cp2_binding_matches(const std::string& source, const char* packed, int fd,
                         uint64_t offset, const PleCp2FileHeader& hdr) {
    struct stat src{}, dst{};
    Cp2Binding b{};
    std::ifstream sidecar(std::string(packed) + ".src", std::ios::binary);
    return sidecar.read(reinterpret_cast<char*>(&b), sizeof b) && sidecar.peek() == EOF &&
           std::memcmp(b.magic, "PLCPsrc1", 8) == 0 && b.type == 8 && b.offset == offset &&
           b.rows == hdr.n_vocab && b.dim == hdr.dim &&
           ::stat(source.c_str(), &src) == 0 && ::fstat(fd, &dst) == 0 &&
           b.source == file_stamp(src) && b.packed == file_stamp(dst);
}

bool stream_fd_into_ram(int fd, uint64_t offset, uint64_t total_bytes, uint8_t* dst) noexcept {
    if (total_bytes == 0) return true;
    if (fd < 0 || dst == nullptr) return false;
    constexpr uint64_t kMaxOff = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (offset > kMaxOff || total_bytes > kMaxOff - offset) return false;
    // Work in bounded windows. DONTNEED can release pages already
    // copied into anonymous RAM, instead of holding both copies until EOF.
    // End interior windows at a page boundary even when the table starts
    // mid-page; DONTNEED on Linux ignores partial pages.
    const long page_bytes = ::sysconf(_SC_PAGESIZE);
    const uint64_t page = page_bytes > 0 ? static_cast<uint64_t>(page_bytes) : PAGE;
    constexpr uint64_t kWindow = 64ull << 20;
    const uint64_t window = std::max(page, kWindow - kWindow % page);
    for (uint64_t done = 0; done < total_bytes;) {
        const uint64_t at = offset + done;
        const uint64_t step = std::min(total_bytes - done, window - at % page);
        if (done == 0) {
            (void) ::posix_fadvise(fd, static_cast<off_t>(at), static_cast<off_t>(step), POSIX_FADV_WILLNEED);
        }
        const uint64_t next_done = done + step;
        if (next_done < total_bytes) {
            const uint64_t next_at = offset + next_done;
            const uint64_t next_step = std::min(total_bytes - next_done, window - next_at % page);
            (void) ::posix_fadvise(fd, static_cast<off_t>(next_at), static_cast<off_t>(next_step), POSIX_FADV_WILLNEED);
        }
        const bool ok = pread_exact(fd, at, step, dst + done);
        (void) ::posix_fadvise(fd, static_cast<off_t>(at), static_cast<off_t>(step), POSIX_FADV_DONTNEED);
        if (!ok) return false;
        done = next_done;
    }
    return true;
}
#else
bool stream_file_into_ram(std::ifstream& ifs, uint64_t offset, uint64_t total_bytes, uint8_t* dst) {
    if (total_bytes == 0) return true;
    if (dst == nullptr) return false;
    if (offset > static_cast<uint64_t>((std::numeric_limits<std::streamoff>::max)())) return false;
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!ifs) return false;
    constexpr size_t kChunk = 4u * 1024u * 1024u;
    uint64_t done = 0;
    while (done < total_bytes) {
        const size_t step = static_cast<size_t>(std::min<uint64_t>(kChunk, total_bytes - done));
        ifs.read(reinterpret_cast<char*>(dst + done), static_cast<std::streamsize>(step));
        if (!ifs) return false;
        done += step;
    }
    return true;
}
#endif

/// Set-associative row cache: 8 ways per set, CLOCK (2nd-chance) replacement inside a set. Bounded by construction.
struct RowCache {
    static_assert(WAYS == 8, "RowCache CLOCK ref_bits requires WAYS == 8");
    uint64_t sets = 0;
    uint64_t set_mask = 0;                // non-zero when sets is a power of two > 1
    uint32_t rb = ROW_BYTES;              // bytes per row
    std::vector<uint32_t> keys;           // sets * WAYS
    std::unique_ptr<uint8_t[]> data;      // sets * WAYS * rb, readable only after a key match
    std::vector<uint8_t> next;            // per-set fill count (0..7), then 8 + CLOCK hand (0..7)
    mutable std::vector<uint8_t> ref_bits;// 1 byte per set = 8 reference bits for 8 ways
    uint64_t used = 0;
    uint8_t simd_tier = 0;                // 0=scalar, 1=avx2, 2=avx512vl (cached once in init)

    void clear() {
        sets = 0;
        set_mask = 0;
        // Closing a large table must also return its key/CLOCK allocations.
        std::vector<uint32_t>().swap(keys);
        data.reset();
        std::vector<uint8_t>().swap(next);
        std::vector<uint8_t>().swap(ref_bits);
        used = 0;
    }

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        rb = row_bytes;
        if (sets == 0 || rb == 0 ||
            sets > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / WAYS) ||
            sets * WAYS > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / rb)) {
            clear();
            return;
        }
        set_mask = (sets > 1 && (sets & (sets - 1)) == 0) ? (sets - 1) : 0;
        keys.assign(static_cast<size_t>(sets * WAYS), EMPTY);
        const size_t capacity = static_cast<size_t>(sets * WAYS * rb);
        data.reset(new uint8_t[capacity]);
        // The complete row is written before its non-EMPTY key is published.
        // First-touch avoids dirtying unused pages on 32 GiB swap=0 hosts.
        next.assign(static_cast<size_t>(sets), 0);
        ref_bits.assign(static_cast<size_t>(sets), 0);
        used = 0;
#if STRATA_PLE_X86 && (defined(__GNUC__) || defined(__clang__))
        const PleSimdCaps& caps = ple_simd_caps();
        simd_tier = caps.avx512vl ? 2u : (caps.avx2 ? 1u : 0u);
#else
        simd_tier = 0u;
#endif
    }
    static uint64_t mix(uint32_t r) noexcept {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    size_t set_index(uint32_t row) const noexcept {
        const uint64_t h = mix(row);
        return static_cast<size_t>(set_mask != 0 ? (h & set_mask) : (h % sets));
    }
    uint32_t match_mask_8(const uint32_t* base_keys, uint32_t needle) const noexcept {
#if STRATA_PLE_X86 && (defined(__GNUC__) || defined(__clang__))
        if (simd_tier == 2u) return rowcache_match_mask_avx512(base_keys, needle);
        if (simd_tier == 1u) return rowcache_match_mask_avx2(base_keys, needle);
#endif
        uint32_t mask = 0;
        for (uint32_t w = 0; w < WAYS; ++w) {
            mask |= static_cast<uint32_t>(base_keys[w] == needle) << w;
        }
        return mask;
    }
    void prefetch_set(uint32_t row) const noexcept {
        if (sets == 0 || row == EMPTY) return;
        const size_t base = set_index(row) * WAYS;
#if STRATA_PLE_X86
        _mm_prefetch(reinterpret_cast<const char*>(&keys[base]), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&keys[base], 0, 3);
#else
        (void) base;
#endif
    }
    const uint8_t* find(uint32_t row, bool touch = true) const {
        if (sets == 0 || row == EMPTY) return nullptr;
        const size_t s = set_index(row);
        const size_t base = s * WAYS;
        const uint32_t hit_mask = match_mask_8(&keys[base], row);
        if (hit_mask != 0u) {
            const uint32_t w = ctz32(hit_mask);
            if (touch) ref_bits[s] |= static_cast<uint8_t>(1u << w);
            return &data[(base + w) * rb];
        }
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0 || row == EMPTY) return;
        const size_t s = set_index(row);
        const size_t base = s * WAYS;
        const uint32_t hit_mask = match_mask_8(&keys[base], row);
        if (hit_mask != 0u) {
            const uint32_t w = ctz32(hit_mask);
            ref_bits[s] |= static_cast<uint8_t>(1u << w);
            return;
        }
        // No individual invalidations: until full, occupied ways are a
        // prefix. The eighth distinct insert leaves 8 + hand 0, exactly
        // where CLOCK used to start. Hits above never advance this byte.
        const uint32_t cursor = next[s];
        uint32_t w;
        if (cursor < WAYS) {
            w = cursor;
            next[s] = static_cast<uint8_t>(cursor + 1);
            ++used;
        } else {
            uint8_t bits = ref_bits[s];
            const uint32_t hand = cursor - WAYS;
            const uint32_t inv = (~static_cast<uint32_t>(bits)) & 0xFFu;
            if (inv == 0u) {
                bits = 0u;
                w = hand;
            } else {
                const uint32_t rot = ((inv >> hand) | (inv << (8u - hand))) & 0xFFu;
                const uint32_t steps = ctz32(rot);
                const uint32_t clear_rot = (1u << steps) - 1u;
                const uint32_t clear_mask = ((clear_rot << hand) | (clear_rot >> (8u - hand))) & 0xFFu;
                bits &= static_cast<uint8_t>(~clear_mask);
                w = (hand + steps) & 7u;
            }
            ref_bits[s] = bits;
            next[s] = static_cast<uint8_t>(WAYS + ((w + 1u) & 7u));
        }
        std::memcpy(&data[(base + w) * rb], bytes, rb);
        keys[base + w] = row;
        ref_bits[s] |= static_cast<uint8_t>(1u << w);
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a straddling row or a requested pair)
    uint32_t ticket = 0;
    struct CompactRanges { uint32_t first, end, hint_first, hint_end; };
    union {
        Use inline_use{};          // one-row-per-page fast path (zero heap allocation)
        CompactRanges ranges;      // flat arrays owned by the compact ticket
    };
    std::vector<Use> extra_uses;
    double issued_us = 0;
    bool has_inline_use = false;
    bool compact = false;
    bool joinable = false;
    uint8_t io_cells = 1;  // a dense read may lease contiguous 8 KiB cells
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)

    void reserve_uses(size_t count) {
        if (count > 1) extra_uses.reserve(count - 1);
    }
    void add_use(const Use& u) {
        if (!has_inline_use) {
            inline_use = u;
            has_inline_use = true;
        } else {
            extra_uses.push_back(u);
        }
    }
    void clear_uses() {
        has_inline_use = false;
        extra_uses.clear();
    }
};

// Large direct-read batches only. Store indices into the existing unsorted
// jobs, not pointers: vector growth cannot invalidate an index. Every hit
// compares the complete page offset. No node alloc/free per distinct page.
struct PageIndex {
    std::vector<uint32_t> slots;

    void clear() { std::vector<uint32_t>().swap(slots); }
    size_t probe(uint64_t page, const std::vector<Job>& jobs) const {
        const size_t mask = slots.size() - 1;
        const uint64_t x = (page / PAGE) * 0x9E3779B97F4A7C15ull;
        size_t i = static_cast<size_t>(x ^ (x >> 32)) & mask;
        while (slots[i] != EMPTY && jobs[slots[i]].offset != page) i = (i + 1) & mask;
        return i;
    }
    void reset(size_t estimate) {
        size_t n = 128;
        // Never speculate on a huge, possibly hot ticket. A second cold chunk
        // can start with the previous table instead of rehashing from 4K.
        estimate = std::min(estimate, std::max<size_t>(4096, slots.size() / 2));
        while (n / 2 < estimate) n *= 2;
        slots.assign(n, EMPTY);
    }
    // Returns jobs.size() when the caller must append the new job.
    size_t index(uint64_t page, const std::vector<Job>& jobs) {
        size_t i = probe(page, jobs);
        if (slots[i] != EMPTY) return slots[i];
        if (jobs.size() >= slots.size() / 2) {
            if (slots.size() > slots.max_size() / 2) throw std::length_error("PleReader page index");
            slots.assign(slots.size() * 2, EMPTY);
            for (size_t j = 0; j < jobs.size(); ++j)
                slots[probe(jobs[j].offset, jobs)] = static_cast<uint32_t>(j);
            i = probe(page, jobs);
        }
        // issue rejects n > UINT32_MAX, so the last legal index is EMPTY-1.
        slots[i] = static_cast<uint32_t>(jobs.size());
        return jobs.size();
    }
};

// Decode tickets have at most 64 requests. Encode input order in the
// aligned page offset's low bits so sorts preserve page/use order without
// moving a destination pointer and separate order word with every miss.
constexpr size_t kStackMisses = 64;
static_assert(kStackMisses <= PAGE && 2 * PAGE <= UINT16_MAX);
struct Miss {
    uint64_t page_order;
    uint32_t row;
    uint16_t in_page, length;

    uint64_t page() const { return page_order & ~(uint64_t(PAGE) - 1); }
    size_t order() const { return size_t(page_order % PAGE); }
};
static_assert(sizeof(Miss) == 16);

// Optional bookkeeping only. The dense path leases, but does not grow,
// the existing max_inflight * 8 KiB O_DIRECT slab.
struct DenseSlots {
    std::array<uint16_t, 1024> position{};
    std::array<uint32_t, 32> free_mask{};
    uint64_t credit = 0;
    uint32_t extra_cells = 0;
};

struct TicketSlot {
    uint32_t id = 0;
    uint32_t pending = 0;  // jobs not yet completed
};

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of 2 pages
    // STRATA_PLE_RAM_NOPIN=1 (opt-in, default OFF): full table resident in non-pinned RAM (0 B SSD I/O during inference).
    uint8_t* ram_table = nullptr;
    size_t ram_prefetch_ahead = 0;        // cached at open() from STRATA_PLE_PREFETCH_OVERLAP / _LOOKAHEAD
    // STRATA_PLE_CP2_PATH=<file.ple2> (opt-in, default OFF): 2-bit CP2 table resident in non-pinned RAM (0 B SSD I/O).
    uint8_t* cp2_table = nullptr;
    uint32_t cp2_dim = 0;
    uint32_t cp2_row_bytes = 0;
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::vector<Job> queue;               // not yet submitted (consumed from queue_head; reset when drained)
    size_t queue_head = 0;
    std::vector<TicketSlot> tickets;      // flat active tickets (pre-reserved; zero heap alloc on issue/collect)
    PageIndex scratch_by_page;
    std::vector<Job> scratch_jobs;        // reusable batch job buffer (zero-alloc steady state)
    bool indexed_job_order = false;
    bool compact_plan = false;
    bool compact_streamed = false;
    // A virtual queue head, used only with no older materialized jobs.
    // A sentinel counts as pending until the cursor reaches the end.
    bool compact_in_queue = false;
    size_t compact_cursor = 0;
    uint32_t subpage_align = 0;
    std::unique_ptr<DenseSlots> dense_slots;
    uint32_t compact_ticket = 0;
    uint8_t* compact_out = nullptr;
    std::vector<uint64_t> compact_keys, compact_sort;
    bool lookahead_enabled = false;
    bool lookahead_ready = false;
    std::vector<uint64_t> lookahead_pages;
    std::vector<uint32_t> lookahead_keys;
    std::vector<uint8_t> lookahead_valid;
    std::unique_ptr<uint8_t[]> lookahead_raw;
    size_t lookahead_capacity = 0;
    uint32_t next_ticket = 1;
    RowCache cache;
    std::unique_ptr<PleRetiredPages> retired_pages;  // indexes only free, completed I/O slots
    std::unique_ptr<PleFlightJoin> flight_join;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    PleKeepaliveActivity keep_activity;
    bool keep_demand_only = false;
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    unsigned submit_batch_limit = 32; // direct I/O, fixed at open; 128 is opt-in on Linux
    bool pair_pages = false;  // direct reads only; existing slab already holds two pages per slot
    bool shared = false;    // protect tickets and counters even if a RAM table needs no I/O thread
    bool threaded = false;
    bool stop = false;
    bool worker_waiting_io = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }
    bool has_work() const { return compact_in_queue || queue_head < queue.size(); }

    uint32_t dense_lease(uint32_t cells) const noexcept {
        uint32_t partial = EMPTY;
        for (uint32_t i = 0; i * 32 < max_inflight; ++i) {
            const uint32_t m = dense_slots->free_mask[i];
            const uint32_t pairs = (m & (m >> 1)) & 0x55555555u;
            const uint32_t quads = (pairs & (pairs >> 2)) & 0x11111111u;
            if (cells == 1) {
                // Spend isolated cells before breaking a pair, then a
                // pair before a full quad. Disk request order is unchanged.
                const uint32_t singles = m & ~(3u * pairs);
                if (singles) return i * 32 + ctz32(singles);
                const uint32_t in_partial_quad = m & ~(15u * quads);
                if (partial == EMPTY && in_partial_quad) partial = i * 32 + ctz32(in_partial_quad);
            } else {
                const uint32_t starts = cells == 2 ? pairs : quads;
                if (starts) return i * 32 + ctz32(starts);
            }
        }
        return cells == 1 ? (partial == EMPTY ? free_slots.back() : partial) : EMPTY;
    }

    void reserve_cells(uint32_t head, uint32_t cells = 1) {
        if (!dense_slots) {
            free_slots.pop_back();
            if (retired_pages) retired_pages->forget(inflight[head].offset, slot_buf(head));
            return;
        }
        auto& d = *dense_slots;
        for (uint32_t s = head; s < head + cells; ++s) {
            // Erase borrowed retired pointers for every cell before it
            // becomes writable, not only for the completion's first cell.
            if (retired_pages) retired_pages->forget(inflight[s].offset, slot_buf(s));
            const size_t p = d.position[s];
            const uint32_t tail = free_slots.back();
            free_slots[p] = tail;
            d.position[tail] = (uint16_t)p;
            free_slots.pop_back();
            d.free_mask[s / 32] &= ~(1u << (s % 32));
        }
        d.extra_cells += cells - 1;
        stats.dense_extra_cells_peak = std::max(stats.dense_extra_cells_peak, d.extra_cells);
    }

    void release_cells(uint32_t head, uint32_t cells = 1) {
        if (!dense_slots) { free_slots.push_back(head); return; }
        auto& d = *dense_slots;
        d.extra_cells -= cells - 1;
        for (uint32_t s = head; s < head + cells; ++s) {
            d.position[s] = (uint16_t)free_slots.size();
            d.free_mask[s / 32] |= 1u << (s % 32);
            free_slots.push_back(s);  // capacity was reserved before any submit
        }
    }

    TicketSlot* find_ticket(uint32_t id) noexcept {
        for (TicketSlot& ts : tickets) {
            if (ts.id == id) return &ts;
        }
        return nullptr;
    }

    void erase_ticket(TicketSlot* ts) noexcept {
        if (ts->id == compact_ticket) {
            compact_ticket = 0;
            compact_out = nullptr;
            compact_keys.clear();
            const uint32_t successor = ts->id == UINT32_MAX ? 1u : ts->id + 1u;
            lookahead_ready = !lookahead_keys.empty() && error.empty() && next_ticket == successor;
            if (!lookahead_ready) clear_lookahead();
        }
        const size_t idx = static_cast<size_t>(ts - tickets.data());
        if (idx + 1 < tickets.size()) tickets[idx] = tickets.back();
        tickets.pop_back();
    }

    void dec_ticket_pending(uint32_t id) noexcept {
        if (TicketSlot* ts = find_ticket(id); ts != nullptr && ts->pending > 0) --ts->pending;
    }

    void stop_compact_queue() noexcept {
        if (compact_in_queue) {
            compact_in_queue = false;
            dec_ticket_pending(compact_ticket);
        }
    }

    void cancel_queued() {
        stop_compact_queue();
        for (size_t i = queue_head; i < queue.size(); ++i) dec_ticket_pending(queue[i].ticket);
        queue.clear();
        queue_head = 0;
    }

    bool join_row(PleFlightJoin::Stage& pending, uint32_t row, uint64_t at,
                  uint8_t* dst, uint32_t& joined_count) {
        if (!flight_join->stage(pending, at, row_bytes, dst, row)) return false;
        ++joined_count;
        return true;
    }

    void retire_joined(uint32_t slot, const uint8_t* data) {
        if (!flight_join) return;
        flight_join->retire(slot, [&](const PleFlightJoin::Use& u) {
            if (data) {
                std::memcpy(u.dst, data + u.offset, row_bytes);
                cache.insert(u.row, data + u.offset);
            }
            dec_ticket_pending(u.ticket);
        });
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        constexpr int kMaxBatch = 128;
        while (has_work() && !free_slots.empty()) {
            const bool stream_compact = compact_in_queue;
            if (!stream_compact && queue[queue_head].keepalive) {
                const uint32_t s = free_slots.back();
                reserve_cells(s);
                inflight[s] = std::move(queue[queue_head++]);
                Job& j = inflight[s];
                j.issued_us = now_us();
                const strata::platform::ReadReq req{j.offset, slot_buf(s), j.length, s};
                std::string kerr;             // a keep-alive read that cannot go out must not fail the reader
                if (file.submit_batch(&req, 1, kerr) < 1) {
                    keep_us = 0;              // no more of them: the SSD may sleep as before
                    j.keepalive = false;
                    release_cells(s);
                    continue;
                }
                last_read_us = j.issued_us;
                continue;
            }
            strata::platform::ReadReq batch[kMaxBatch];
            uint32_t slots[kMaxBatch];
            uint8_t leases[kMaxBatch];
            const bool dense = stream_compact && dense_slots && !subpage_align;
            const size_t available_jobs = stream_compact ? compact_keys.size() - compact_cursor
                                                         : queue.size() - queue_head;
            const size_t avail = std::min<size_t>(
                std::min<size_t>((size_t) submit_batch_limit, available_jobs), free_slots.size());
            int n = 0;
            while (n < (int) avail && (!dense || !free_slots.empty())) {
                if (stream_compact ? compact_cursor == compact_keys.size() : queue[queue_head + (size_t)n].keepalive)
                    break;
                uint32_t s;
                if (dense) s = take_dense_job();
                else {
                    s = free_slots.back();
                    reserve_cells(s);
                    // Future in-flight storage is the only Job storage for
                    // streamed plans, including on a partial submission.
                    if (stream_compact) inflight[s] = next_compact_job(compact_cursor);
                }
                slots[n] = s;
                const Job& qj = stream_compact ? inflight[s] : queue[queue_head + (size_t)n];
                leases[n] = qj.io_cells;
                batch[n] = strata::platform::ReadReq{qj.offset, slot_buf(s), qj.length, s};
                ++n;
            }
            const double t0 = now_us();
            const int submitted = file.submit_batch(batch, n, error);
            const double t1 = now_us();
            if (submitted > 0) {
                last_read_us = t0;
                stats.submit_us += t1 - t0;
                stats.reads += (uint64_t) submitted;
                if (stream_compact) {
                    // The cursor's sentinel protects compact_keys and out
                    // while there may be zero accepted jobs between refills.
                    if (TicketSlot* ts = find_ticket(compact_ticket)) ts->pending += (uint32_t)submitted;
                }
                for (int i = 0; i < submitted; ++i) {
                    const uint32_t s = slots[i];
                    if (!stream_compact) inflight[s] = std::move(queue[queue_head++]);
                    inflight[s].issued_us = t0;
                    if (inflight[s].joinable)
                        flight_join->publish(s, inflight[s].offset, inflight[s].length);
                }
            }
            if (submitted < n) {
                for (int i = n; i-- > submitted;) release_cells(slots[i], leases[i]);
                cancel_queued();
                return false;
            }
            if (stream_compact && compact_cursor == compact_keys.size()) stop_compact_queue();
        }
        if (queue_head == queue.size()) {
            queue.clear();
            queue_head = 0;
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (or a real SSD demand in demand-only mode).
    double keepalive_due(double now) const {
        return keep_activity.due(now, last_read_us, keep_us, keep_window_us, !error.empty(), keep_demand_only);
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    void clear_lookahead() noexcept {
        lookahead_ready = false;
        lookahead_keys.clear();
        lookahead_valid.clear();
        // The payload is private scratch. Only a complete copy and a
        // freshly set valid bit can expose a row in a subsequent ticket.
    }

    // Filter next-chunk IDs using the exact union of required pages. A row
    // straddling two independently requested pages is still only kept if
    // a single actual queued extent contains it. Nothing here extends I/O.
    size_t plan_lookahead(size_t requests, const uint32_t* rows, size_t n) {
        lookahead_keys.clear();
        if (!lookahead_enabled || !rows || n < LOOKAHEAD_MIN_HITS || n > COMPACT_MAX_ROWS ||
            requests < (1u << 18) || compact_keys.size() < requests / 3) return 0;
        const size_t max_rows = LOOKAHEAD_BYTES / row_bytes;
        if (max_rows < LOOKAHEAD_MIN_HITS) return 0;
        const uint64_t base_page = table_offset / PAGE;
        const uint64_t pages = (table_offset + n_rows * row_bytes - 1) / PAGE - base_page + 1;
        if (pages > (1u << 23)) return 0;  // at most 1 MiB of page bitmap
        lookahead_pages.assign((size_t)((pages + 63) / 64), 0);
        size_t covered_pages = 0;
        const auto set = [&](uint64_t p) {
            p -= base_page;
            uint64_t& bits = lookahead_pages[(size_t)(p / 64)];
            const uint64_t bit = uint64_t{1} << (p % 64);
            covered_pages += (bits & bit) == 0;
            bits |= bit;
        };
        const auto has = [&](uint64_t p) {
            p -= base_page;
            return (lookahead_pages[(size_t)(p / 64)] >> (p % 64)) & 1u;
        };
        uint32_t prev = EMPTY;
        for (const uint64_t key : compact_keys) {
            const uint32_t row = (uint32_t)(key >> 32);
            if (prev == row) continue;
            prev = row;
            const uint64_t at = table_offset + (uint64_t)row * row_bytes;
            set(at / PAGE);
            set((at + row_bytes - 1) / PAGE);
        }
        // Diffuse sparse/mixed prompts did not justify scanning the next
        // keys. Keep this read-only experiment for dense demand windows.
        if (covered_pages * 20 < pages) return 0;
        const size_t cap = std::min(n, max_rows * 2);
        for (size_t i = 0; i < n && lookahead_keys.size() < cap; ++i) {
            if (rows[i] >= n_rows) continue;
            const uint64_t at = table_offset + (uint64_t)rows[i] * row_bytes;
            if (has(at / PAGE) && has((at + row_bytes - 1) / PAGE) && !cache.find(rows[i], false))
                lookahead_keys.push_back(rows[i]);
        }
        if (lookahead_keys.size() < LOOKAHEAD_MIN_HITS) return 0;
        std::sort(lookahead_keys.begin(), lookahead_keys.end());
        lookahead_keys.erase(std::unique(lookahead_keys.begin(), lookahead_keys.end()), lookahead_keys.end());
        // Exact current demands already enter the normal cache. Spend this
        // separate budget on other rows on those pages, not copies of hits.
        if (cache.sets) {
            size_t i = 0, kept = 0;
            for (const uint32_t row : lookahead_keys) {
                while (i < compact_keys.size() && (compact_keys[i] >> 32) < row) ++i;
                if (i == compact_keys.size() || (compact_keys[i] >> 32) != row)
                    lookahead_keys[kept++] = row;
            }
            lookahead_keys.resize(kept);
        }
        return lookahead_keys.size() >= LOOKAHEAD_MIN_HITS ? std::min(max_rows, lookahead_keys.size()) : 0;
    }

    void use_lookahead(uint8_t* out) {
        if (!lookahead_ready) return;
        size_t h = 0, kept = 0;
        for (const uint64_t key : compact_keys) {
            const uint32_t row = (uint32_t)(key >> 32);
            while (h < lookahead_keys.size() && lookahead_keys[h] < row) ++h;
            if (h < lookahead_keys.size() && lookahead_keys[h] == row && lookahead_valid[h]) {
                const size_t dst = static_cast<size_t>(static_cast<uint32_t>(key)) * row_bytes;
                std::memcpy(out + dst, lookahead_raw.get() + h * row_bytes, row_bytes);
                ++stats.lookahead_hits;
            } else {
                compact_keys[kept++] = key;
            }
        }
        compact_keys.resize(kept);
        clear_lookahead();
    }

    struct CompactExtent {
        uint64_t offset;
        uint32_t bytes, begin, end, shared, trimmed;
    };

    CompactExtent measure_compact(size_t i) const {
        const auto& keys = compact_keys;
        const uint32_t rb = row_bytes;
        const auto addr = [&](size_t k) { return table_offset + (keys[k] >> 32) * rb; };
        const auto first_page = [&](size_t k) { return addr(k) / PAGE * PAGE; };
        const auto group_end = [&](size_t i, uint64_t page) {
            while (i < keys.size() && first_page(i) == page) ++i;
            return i;
        };
        const uint64_t first = first_page(i);
        size_t end = group_end(i + 1, first);
        uint64_t last = addr(end - 1) + rb - 1;
        size_t shared_rows = end - i - 1;
        // If a row already requires the second page, use its bytes
        // without issuing the same page independently. Otherwise this
        // is a two-page gather only when the existing pair flag is on.
        if (end < keys.size() && first_page(end) - first == PAGE &&
            (pair_pages || last - first >= PAGE)) {
            const size_t next = group_end(end + 1, first_page(end));
            const uint64_t next_last = addr(next - 1) + rb - 1;
            if (next_last - first < 2 * PAGE) {
                shared_rows += next - end - 1;
                end = next;
                last = next_last;
            }
        }
        CompactExtent ext{first, (uint32_t)((last - first) / PAGE + 1) * PAGE,
                          (uint32_t)i, (uint32_t)end, (uint32_t)shared_rows, 0};
        if (subpage_align) {
            // Page deduplication/optional pairing is already final.
            // Round only demand's enclosing interval; keep the same
            // aligned I/O destination, slot and submission order.
            const uint32_t mask = subpage_align - 1;
            const uint32_t begin = (uint32_t)(addr(i) - first) & ~mask;
            const uint32_t limit = ((uint32_t)(last - first) | mask) + 1;
            const uint32_t bytes = limit - begin;
            if (bytes < ext.bytes) {
                ext.trimmed = ext.bytes - bytes;
                ext.offset = first + begin;
                ext.bytes = bytes;
            }
        }
        return ext;
    }

    Job materialize_compact(const CompactExtent& ext) {
        stats.dedup_rows += ext.shared;
        if (ext.trimmed) {
            ++stats.subpage_plans;
            stats.subpage_bytes_trimmed += ext.trimmed;
        }
        Job j;
        j.offset = ext.offset;
        j.length = ext.bytes;
        j.ticket = compact_ticket;
        j.compact = true;
        j.ranges = Job::CompactRanges{ext.begin, ext.end, 0, 0};
        return j;
    }

    Job next_compact_job(size_t& i) {
        const CompactExtent ext = measure_compact(i);
        i = ext.end;
        return materialize_compact(ext);
    }

    uint32_t take_dense_job() {
        CompactExtent ext = measure_compact(compact_cursor);
        auto& slots = *dense_slots;
        // Count four credits per unrequested gap page against one credit
        // per baseline requested page. No lookahead (or extra I/O) needed
        // to establish the hard per-ticket +25% read-byte ceiling.
        uint64_t credit = slots.credit + ext.bytes / PAGE;
        uint32_t head = dense_lease(1), cells = 1;
        uint32_t merged = 0, gaps = 0;
        while (ext.end < compact_keys.size() && free_slots.size() > 1) {
            const CompactExtent tail = measure_compact(ext.end);
            const uint64_t end = ext.offset + ext.bytes;
            const uint64_t gap = tail.offset > end ? (tail.offset - end) / PAGE : 0;
            const uint64_t bytes = std::max(end, tail.offset + tail.bytes) - ext.offset;
            if (gap > 3 || bytes > 8 * PAGE || credit + tail.bytes / PAGE < gap * 4) break;
            const uint32_t need = bytes <= 2 * PAGE ? 1u : bytes <= 4 * PAGE ? 2u : 4u;
            // Restrict the theoretical queue-depth reduction to 1/8.
            if (slots.extra_cells + need - 1 > max_inflight / 8) break;
            const uint32_t free = dense_lease(need);
            if (free == EMPTY) break;
            head = free;
            cells = need;
            credit = credit + tail.bytes / PAGE - gap * 4;
            gaps += (uint32_t)gap;
            ++merged;
            ext.end = tail.end;
            ext.bytes = (uint32_t)bytes;
            ext.shared += tail.shared;
        }
        slots.credit = credit;
        stats.dense_reads_elided += merged;
        stats.dense_gap_bytes += (uint64_t)gaps * PAGE;
        compact_cursor = ext.end;
        reserve_cells(head, cells);
        inflight[head] = materialize_compact(ext);
        inflight[head].io_cells = (uint8_t)cells;
        return head;
    }

    // Immutable encoded RAM rows, private output. CP2 and Q8_0
    // differ only in row width, prefetch policy and the row consumer.
    template<class Consume>
    void visit_resident(std::unique_lock<std::mutex>& lk, const uint32_t* rows, size_t n,
                        const uint8_t* src, uint32_t stride, size_t ahead, Consume consume) {
        if (n == 0) return;
        if (rows == nullptr || src == nullptr) return;
        const uint64_t limit = n_rows;
        const bool was_locked = lk.owns_lock();
        if (was_locked) lk.unlock();
        const auto address = [&](size_t i) { return src + uint64_t(rows[i]) * stride; };
        uint64_t hits = 0;
        if (ahead == 0) {
            for (size_t i = 0; i < n; ++i) {
                const bool valid = rows[i] < limit;
                consume(i, valid ? address(i) : nullptr);
                hits += valid;
            }
        } else {
            const size_t pre_init = std::min(n, ahead);
            for (size_t i = 0; i < pre_init; ++i)
                if (rows[i] < limit) prefetch_row_lines(address(i), stride);
            const size_t ahead2 = ahead * 2;
            const size_t l1_end = (n > ahead) ? (n - ahead) : 0;
            const size_t l2_end = (n > ahead2) ? (n - ahead2) : 0;
            for (size_t i = 0; i < n; ++i) {
                if (i < l1_end && rows[i + ahead] < limit)
                    prefetch_row_lines(address(i + ahead), stride);
                if (i < l2_end && rows[i + ahead2] < limit)
                    prefetch_row_lines_l2(address(i + ahead2), stride);
                const bool valid = rows[i] < limit;
                consume(i, valid ? address(i) : nullptr);
                hits += valid;
            }
        }
        if (was_locked) lk.lock();
        stats.requests += n;
        stats.cache_hits += hits;
    }

    template<class Consume>
    void visit_ram(std::unique_lock<std::mutex>& lk, const uint32_t* rows, size_t n, Consume consume) {
        visit_resident(lk, rows, n, ram_table, row_bytes, ram_prefetch_ahead, consume);
    }

    // All three Direct planners share the same ordered cache/retired/join
    // lookup. Only their description of an unsatisfied row differs.
    template<class MissSink>
    void visit_direct_misses(const uint32_t* rows, size_t n, uint8_t* dst, bool can_join,
                             PleFlightJoin::Stage& joined, uint32_t& joined_count, MissSink emit) {
        const uint32_t rb = row_bytes;
        const uint64_t limit = n_rows;
        size_t i = 0;
        stats.requests += n;
        constexpr size_t kCachePrefetchAhead = 4;
        const bool prefetch_cache = cache.sets != 0 && n > 1;
        const size_t pre_end = (prefetch_cache && n > kCachePrefetchAhead) ? (n - kCachePrefetchAhead) : 0;
        if (prefetch_cache) {
            const size_t pre = std::min(n, kCachePrefetchAhead);
            for (size_t p = 0; p < pre; ++p) {
                if (rows[p] < limit) cache.prefetch_set(rows[p]);
            }
        }
        try {
            for (; i < n; ++i, dst += rb) {
                if (i < pre_end) {
                    const uint32_t next_row = rows[i + kCachePrefetchAhead];
                    if (next_row < limit) cache.prefetch_set(next_row);
                }
                const uint32_t row = rows[i];
                if (row >= limit) { std::memset(dst, 0, rb); continue; }
                if (const uint8_t* hit = cache.find(row)) {
                    std::memcpy(dst, hit, rb);
                    ++stats.cache_hits;
                    continue;
                }
                const uint64_t at = table_offset + uint64_t(row) * rb;
                if (retired_pages && retired_pages->copy_row(at, rb, dst)) {
                    ++stats.retired_page_hits;
                    cache.insert(row, dst);
                    continue;
                }
                if (!can_join || !join_row(joined, row, at, dst, joined_count)) emit(i, row, at, dst);
            }
        } catch (...) {
            // A planner allocation can fail. Preserve counts for exactly
            // the prefix attempted before propagating its rollback.
            stats.requests -= n - i - 1;
            throw;
        }
    }

    // Only large cold/mixed gathers use this path. Pack row and original
    // output index into 8 bytes instead of a per-page vector of 16-byte Uses.
    uint32_t plan_compact(uint32_t id, const uint32_t* rows, size_t n, uint8_t* out,
                          const uint32_t* next_rows, size_t next_n,
                          PleFlightJoin::Stage& joined, uint32_t& joined_count) {
        const bool can_join = !lookahead_ready && flight_join && flight_join->active();
        const uint32_t rb = row_bytes;
        auto& keys = compact_keys;
        visit_direct_misses(rows, n, out, can_join, joined, joined_count,
                            [&](size_t i, uint32_t row, uint64_t, uint8_t*) {
            // Keep array capacities within the same per-ticket ceiling
            // even when an earlier (mostly warm) prompt grew only partway.
            if (keys.size() == keys.capacity())
                keys.reserve(std::min(n, std::max<size_t>(256, keys.size() * 2)));
            keys.push_back((static_cast<uint64_t>(row) << 32) | i);
        });
        if (keys.empty()) { clear_lookahead(); return 0; }
        // Stable radix on the row (monotone in file address). Retain request
        // order within any repeated row. Skip constant digits.
        if (keys.size() < 256) {
            std::sort(keys.begin(), keys.end());
        } else if (!std::is_sorted(keys.begin(), keys.end())) {
            PleRowRadix digits;
            for (const uint64_t key : keys) digits.add(static_cast<uint32_t>(key >> 32));
            if (compact_sort.capacity() < keys.size()) compact_sort.reserve(keys.size());
            compact_sort.resize(keys.size());
            for (unsigned p = 0; p < 4; ++p) {
                auto* count = digits.positions(p, static_cast<uint32_t>(keys.front() >> 32), keys.size());
                if (!count) continue;
                for (const uint64_t key : keys) compact_sort[count[(key >> (32 + p * 8)) & 255u]++] = key;
                keys.swap(compact_sort);
            }
        }
        use_lookahead(out);
        if (keys.empty()) return 0;
        size_t lookahead_limit = 0, lookahead_pos = 0;
        if (next_rows) {
            try {
                lookahead_limit = plan_lookahead(n, next_rows, next_n);
                if (lookahead_limit) {
                    const size_t bytes = lookahead_limit * rb;
                    if (bytes > lookahead_capacity) {
                        lookahead_raw.reset();
                        lookahead_capacity = 0;
                        lookahead_raw.reset(new uint8_t[bytes]);
                        lookahead_capacity = bytes;
                    }
                    lookahead_valid.assign(lookahead_limit, 0);
                } else {
                    clear_lookahead(); // a rejected shortlist is not ready to use
                }
            } catch (const std::bad_alloc&) {
                // None of the current demand has been queued. Dropping
                // optional state cannot change the foreground request.
                lookahead_limit = 0;
                clear_lookahead();
            }
        }
        compact_ticket = id;
        compact_out = out;
        ++stats.compact_plans;
        // A warm/mixed prompt with few misses is cheap to materialize; do
        // not move work onto the completion worker in that case.
        if (compact_streamed && !lookahead_limit && queue.empty() &&
            keys.size() >= std::max<size_t>(4096, n / 2)) {
            compact_cursor = 0;
            if (dense_slots) dense_slots->credit = 0;
            compact_in_queue = true;
            ++stats.compact_streamed_plans;
            return 1;  // virtual queue head; pump adds submitted jobs
        }
        const size_t queue_begin = queue.size();
        // Compact sorted hints in place before any jobs are visible.
        // The accepted prefix can never overtake the candidate cursor.
        uint32_t accepted = 0;
        for (size_t i = 0; i < keys.size();) {
            Job j = next_compact_job(i);
            j.ranges.hint_first = accepted;
            if (lookahead_limit) {
                // Hints borrow actual demand extents. Keep their byte-range
                // check separate; an optional short row must not fail demand.
                while (lookahead_pos < lookahead_keys.size() && accepted < lookahead_limit) {
                    const uint32_t row = lookahead_keys[lookahead_pos];
                    const uint64_t at = table_offset + static_cast<uint64_t>(row) * rb;
                    if (at < j.offset) { ++lookahead_pos; continue; }
                    if (at - j.offset >= j.length || rb > j.length - (at - j.offset)) break;
                    lookahead_keys[accepted++] = row;
                    ++lookahead_pos;
                }
            }
            j.ranges.hint_end = accepted;
            queue.push_back(std::move(j));
        }
        lookahead_keys.resize(accepted);
        return static_cast<uint32_t>(queue.size() - queue_begin);
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            release_cells(s, j.io_cells);
            return true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            if (j.joinable) retire_joined(s, nullptr);
            j.clear_uses();
            dec_ticket_pending(j.ticket);
            release_cells(s, j.io_cells);
            return false;
        }
        strata::core::progress_beat();   // #4682: a slow drive that still returns rows is not a stopped engine (--ple-io direct: random 4 KiB reads, 16 a token)
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        // The planners bound every demand span by the submitted extent
        // (and joins independently check that same extent before publishing).
        // Walk the uses only for a short completion, e.g. a partial EOF
        // page. Never scatter until all required bytes have been checked.
        bool short_read = false;
        if (c.bytes < j.length) {
            const uint64_t compact_last = (j.compact && j.ranges.end > j.ranges.first)
                ? table_offset + (compact_keys[j.ranges.end - 1] >> 32) * row_bytes - j.offset + row_bytes : 0;
            short_read = compact_last > c.bytes ||
                         (j.has_inline_use && static_cast<uint64_t>(j.inline_use.in_page) + row_bytes > c.bytes);
            if (!short_read) {
                for (const Use& u : j.extra_uses) {
                    if (static_cast<uint64_t>(u.in_page) + row_bytes > c.bytes) { short_read = true; break; }
                }
            }
            if (!short_read && j.joinable) short_read = flight_join->short_read(s, c.bytes);
        }
        if (short_read) {
            error = "PleReader: short read inside the table";
            cancel_queued();
            if (j.joinable) retire_joined(s, nullptr);
            j.clear_uses();
            dec_ticket_pending(j.ticket);
            release_cells(s, j.io_cells);
            return false;
        }
        if (retired_pages) retired_pages->publish(j.offset, buf, std::min(c.bytes, j.length));
        uint32_t last_cached = EMPTY;
        if (j.compact) {
            // Success validated the maximum end offset, even on the last
            // (short) file page. A single slot owns the whole requested row.
            for (uint32_t k = j.ranges.first; k < j.ranges.end; ++k) {
                const uint64_t key = compact_keys[k];
                const uint32_t row = static_cast<uint32_t>(key >> 32);
                const uint64_t src = table_offset + static_cast<uint64_t>(row) * row_bytes - j.offset;
                const size_t dst = static_cast<size_t>(static_cast<uint32_t>(key)) * row_bytes;
                std::memcpy(compact_out + dst, buf + src, row_bytes);
                if (row != last_cached) cache.insert(row, buf + src);
                last_cached = row;
            }
            for (uint32_t h = j.ranges.hint_first; h < j.ranges.hint_end; ++h) {
                const uint64_t src = table_offset + static_cast<uint64_t>(lookahead_keys[h]) * row_bytes - j.offset;
                if (src + row_bytes <= c.bytes) {
                    std::memcpy(lookahead_raw.get() + static_cast<size_t>(h) * row_bytes, buf + src, row_bytes);
                    lookahead_valid[h] = 1;
                }
            }
        } else if (j.has_inline_use) {
            std::memcpy(j.inline_use.dst, buf + j.inline_use.in_page, row_bytes);
            cache.insert(j.inline_use.row, buf + j.inline_use.in_page);
            last_cached = j.inline_use.row;
        }
        for (const Use& u : j.extra_uses) {
            std::memcpy(u.dst, buf + u.in_page, row_bytes);
            // A consecutive repeat can only set the same CLOCK reference
            // bit again. Never skip across another insert (possible eviction).
            if (u.row != last_cached) cache.insert(u.row, buf + u.in_page);
            last_cached = u.row;
        }
        if (j.joinable) retire_joined(s, buf);
        dec_ticket_pending(j.ticket);
        j.clear_uses();
        release_cells(s, j.io_cells);
        return true;
    }

    // Refill only after retiring a group of completions. Pumping from finish()
    // offered one slot at a time, reducing Linux io_submit to a syscall per
    // page on long prompts. Never wait for more completions to form a batch.
    bool refill() {
        return !error.empty() || !has_work() || pump();
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        if (got == nullptr || n <= 0) return refill();
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok && refill();
    }

    bool release_delayed() {
        const double now = now_us();
        // Stable compaction: a whole batch can become ready together. Keep
        // draining completed slots after a failed read, just like process().
        size_t keep = 0;
        bool ok = true;
        for (size_t i = 0; i < delayed.size(); ++i) {
            if (stop || now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                if (!finish(delayed[i])) ok = false;
            } else {
                if (keep != i) delayed[keep] = delayed[i];
                ++keep;
            }
        }
        delayed.resize(keep);
        return ok && refill();
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || has_work() || busy())) {
                if (keep_us <= 0) { cv_work.wait(lk); continue; }
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else {
                    // Recheck extremely long periods daily instead of overflowing chrono's nanoseconds.
                    const auto wait_us = static_cast<int64_t>(std::clamp(due - now, 1000.0, 86400.0e6));
                    cv_work.wait_for(lk, std::chrono::microseconds(wait_us));
                }
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            worker_waiting_io = true;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            worker_waiting_io = false;
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes,
                     uint32_t packed_cp2_dim, int validated_source_fd) try {
    close();
    err.clear();
    struct OpenGuard {
        PleReader* self;
        bool committed = false;
        ~OpenGuard() { if (!committed) self->close(); }
    } open_guard{this};
    std::string source = path;
    if (validated_source_fd >= 0) {
#ifdef __linux__
        // A plain dup shares the file flags; it cannot independently add
        // O_DIRECT. Reopen the pinned inode, never the replaceable name.
        source = "/proc/self/fd/" + std::to_string(validated_source_fd);
#else
        err = "PleReader: a descriptor-bound GGUF open requires Linux";
        return false;
#endif
    }
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    impl_->row_bytes = row_bytes;
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->shared = io_thread;
    impl_->ram_prefetch_ahead = ple_prefetch_overlap_on() ? ple_prefetch_lookahead() : 0;
    if (impl_->tickets.capacity() < 64) impl_->tickets.reserve(64);
    if (impl_->queue.capacity() < 64) impl_->queue.reserve(64);
    // close() has already cleared the cursor and keepalive/worker state.

    // STRATA_PLE_CP2_PATH=<file.ple2> (opt-in, default OFF): stream the 2-bit CP2 PLE table once into
    // non-pinned RAM (0 B SSD I/O during inference, zero VirtualLock) and decode on-the-fly in `issue`.
    const char* cp2_env = std::getenv("STRATA_PLE_CP2_PATH");
    if (packed_cp2_dim && (!cp2_env || !*cp2_env)) {
        err = "PleReader: packed CP2 requires STRATA_PLE_CP2_PATH";
        return false;
    }
    if (cp2_env != nullptr && cp2_env[0] != '\0') {
        uint64_t file_sz = 0;
        PleCp2FileHeader hdr{};
#ifdef __linux__
        ScopedRoFd ro_fd;
        if (!open_ro_fd(cp2_env, ro_fd, file_sz)) {
            err = std::string("PleReader: failed to open STRATA_PLE_CP2_PATH: ") + cp2_env;
            return false;
        }
        if (file_sz < sizeof(PleCp2FileHeader)) {
            err = "PleReader: STRATA_PLE_CP2_PATH file is shorter than 24-byte header";
            return false;
        }
        if (!pread_exact(ro_fd.fd, 0, sizeof(hdr), reinterpret_cast<uint8_t*>(&hdr)) ||
            std::memcmp(hdr.magic, "PLCP", 4) != 0 || hdr.version != 1u) {
            err = "PleReader: invalid .ple2 header (expected magic PLCP, version 1)";
            return false;
        }
#else
        std::ifstream ifs(cp2_env, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            err = std::string("PleReader: failed to open STRATA_PLE_CP2_PATH: ") + cp2_env;
            return false;
        }
        const std::streamoff raw_sz = ifs.tellg();
        if (raw_sz < static_cast<std::streamoff>(sizeof(PleCp2FileHeader))) {
            err = "PleReader: STRATA_PLE_CP2_PATH file is shorter than 24-byte header";
            return false;
        }
        file_sz = static_cast<uint64_t>(raw_sz);
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || std::memcmp(hdr.magic, "PLCP", 4) != 0 || hdr.version != 1u) {
            err = "PleReader: invalid .ple2 header (expected magic PLCP, version 1)";
            return false;
        }
#endif
        const size_t expected_rb = ple_cp2_row_bytes(hdr.dim);
        if (hdr.dim == 0 || expected_rb == 0 || hdr.row_bytes != expected_rb ||
            hdr.dim > PAGE / sizeof(float)) {
            err = "PleReader: invalid .ple2 dim or row_bytes";
            return false;
        }
        const uint32_t f32_row_bytes = hdr.dim * static_cast<uint32_t>(sizeof(float));
        if (packed_cp2_dim && (packed_cp2_dim != hdr.dim || hdr.n_vocab != n_rows ||
                               hdr.dim % 32 != 0 || row_bytes != (hdr.dim / 32) * 34)) {
            err = "PleReader: CP2 geometry does not match the Q8_0 GGUF";
            return false;
        }
        if (!packed_cp2_dim && row_bytes != f32_row_bytes) {
            err = "PleReader: row_bytes (" + std::to_string(row_bytes) +
                  ") does not match .ple2 FP32 output size (" + std::to_string(f32_row_bytes) + ")";
            return false;
        }
        // A standalone converter may ask to infer the count with zero.
        // An explicit vocabulary is an agreement, not a suggestion.
        if (n_rows && hdr.n_vocab != n_rows) {
            err = "PleReader: .ple2 n_vocab differs from requested row count";
            return false;
        }
        if (hdr.n_vocab == 0 ||
            hdr.n_vocab > (std::numeric_limits<uint64_t>::max)() / hdr.row_bytes) {
            err = "PleReader: invalid .ple2 n_vocab";
            return false;
        }
        const uint64_t payload_bytes = hdr.n_vocab * static_cast<uint64_t>(hdr.row_bytes);
        if (payload_bytes > file_sz - sizeof(PleCp2FileHeader) ||
            payload_bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "PleReader: .ple2 payload extends past EOF";
            return false;
        }
        if (packed_cp2_dim) {
#ifdef __linux__
            if (payload_bytes != file_sz - sizeof(PleCp2FileHeader) ||
                !cp2_binding_matches(source, cp2_env, ro_fd.fd, table_offset, hdr)) {
                err = "PleReader: missing or stale CP2 binding; reconvert or run convert_ple_to_cp2.py --verify";
                return false;
            }
#else
            err = "PleReader: native CP2 binding requires Linux";
            return false;
#endif
        }
        std::string refusal;
        if (!resident_ram_fits(payload_bytes, refusal)) {
            err = "PleReader: cannot load STRATA_PLE_CP2_PATH: " + refusal;
            return false;
        }
        std::unique_ptr<uint8_t, decltype(&free_nopin_ram)> buf(
            alloc_nopin_ram(static_cast<size_t>(payload_bytes)), &free_nopin_ram);
        if (buf == nullptr) {
            err = "PleReader: failed to allocate non-pinned RAM for .ple2 table";
            return false;
        }
#ifdef __linux__
        const bool cp2_loaded = stream_fd_into_ram(ro_fd.fd, sizeof(PleCp2FileHeader), payload_bytes, buf.get());
#else
        const bool cp2_loaded = stream_file_into_ram(ifs, sizeof(PleCp2FileHeader), payload_bytes, buf.get());
#endif
        if (!cp2_loaded) {
            err = "PleReader: short read while loading .ple2 table into RAM";
            return false;
        }
        if (packed_cp2_dim) {
#ifdef __linux__
            if (!cp2_binding_matches(source, cp2_env, ro_fd.fd, table_offset, hdr)) {
                err = "PleReader: CP2 binding changed during load";
                return false;
            }
#endif
            // Reuse the existing raw-RAM gather. Never stage FP32 inside PleTable's
            // smaller quantized row buffers or dequantize a second time as Q8_0.
            impl_->ram_table = buf.release();
            impl_->row_bytes = hdr.row_bytes;
        } else {
            impl_->cp2_table = buf.release();
            impl_->cp2_dim = hdr.dim;
            impl_->cp2_row_bytes = hdr.row_bytes;
            impl_->row_bytes = f32_row_bytes;
        }
        impl_->n_rows = hdr.n_vocab;
        impl_->error.clear();
        reset_stats();
        std::fprintf(stderr, "PleReader: STRATA_PLE_CP2_PATH loaded %.2f GiB (%llu rows, dim=%u) into non-pinned RAM (no row I/O after load)\n",
                     static_cast<double>(payload_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<unsigned long long>(hdr.n_vocab), hdr.dim);
        open_guard.committed = true;
        return true;
    }

    if (!n_rows) { err = "PleReader: an empty table has no rows"; return false; }
    if (n_rows > (std::numeric_limits<uint64_t>::max)() / static_cast<uint64_t>(row_bytes)) {
        err = "PleReader: table byte size overflows uint64_t";
        return false;
    }
    const uint64_t total_bytes = n_rows * static_cast<uint64_t>(row_bytes);

    // STRATA_PLE_RAM_NOPIN=1 (opt-in, default OFF): stream the full PLE table once into non-pinned RAM
    // (VirtualAlloc without VirtualLock on Windows to avoid ERROR_WORKING_SET_QUOTA 1453 on 32 GB hosts),
    // then close the file handle so inference performs zero SSD I/O and zero keepalive reads.
    const bool nopin_requested = env_flag_eq1("STRATA_PLE_RAM_NOPIN");
    std::string nopin_refusal;
    if (nopin_requested && total_bytes <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        uint64_t file_sz = 0u;
#ifdef __linux__
        ScopedRoFd ro_fd;
        const bool file_ok = open_ro_fd(source.c_str(), ro_fd, file_sz);
#else
        std::ifstream ifs(source, std::ios::binary | std::ios::ate);
        const std::streamoff raw_sz = ifs.is_open() ? static_cast<std::streamoff>(ifs.tellg()) : static_cast<std::streamoff>(-1);
        const bool file_ok = (raw_sz >= 0);
        if (file_ok) file_sz = static_cast<uint64_t>(raw_sz);
#endif
        if (!file_ok) nopin_refusal = "cannot open the validated PLE file " + path;
        else if (table_offset > file_sz || total_bytes > file_sz - table_offset)
            nopin_refusal = "the PLE table extends past the end of " + path;
        else {
            const bool nopin_ram_ok = resident_ram_fits(total_bytes, nopin_refusal);
            uint8_t* buf = nopin_ram_ok ? alloc_nopin_ram(static_cast<size_t>(total_bytes)) : nullptr;
            if (buf != nullptr) {
#ifdef __linux__
                const bool ram_loaded = stream_fd_into_ram(ro_fd.fd, table_offset, total_bytes, buf);
#else
                const bool ram_loaded = stream_file_into_ram(ifs, table_offset, total_bytes, buf);
#endif
                if (ram_loaded) {
                    impl_->ram_table = buf;
                    impl_->error.clear();
                    reset_stats();
                    std::fprintf(stderr, "PleReader: STRATA_PLE_RAM_NOPIN=1 loaded %.2f GiB into non-pinned RAM (SSD I/O = 0 B)\n",
                                 static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0));
                    open_guard.committed = true;
                    return true;
                }
                free_nopin_ram(buf);
                nopin_refusal = "short read while loading the PLE table into RAM";
            } else if (nopin_ram_ok) {
                nopin_refusal = "cannot allocate the complete non-pinned PLE table";
            }
        }
    } else if (nopin_requested) {
        nopin_refusal = "the PLE table does not fit the address space";
    }

    if (env_flag_eq1("STRATA_STRICT_ZERO_SSD")) {
        err = nopin_requested
            ? "PleReader: STRATA_STRICT_ZERO_SSD=1 refuses DirectFile fallback: " + nopin_refusal
            : "PleReader: STRATA_STRICT_ZERO_SSD=1 forbids DirectFile SSD reads (set STRATA_PLE_CP2_PATH or STRATA_PLE_RAM_NOPIN=1)";
        close();
        return false;
    }

#if defined(__linux__)
    // Keep both production defaults enabled; explicit zero selects the
    // original read/planner path for reproducible DirectFile A/Bs.
    impl_->pair_pages = env_flag_default_on("STRATA_PLE_PAIR_PAGES");
    impl_->indexed_job_order = env_flag_default_on("STRATA_PLE_INDEXED_JOB_ORDER");
    impl_->compact_plan = env_flag_default_on("STRATA_PLE_COMPACT_PLAN");
    impl_->compact_streamed = env_flag_default_on("STRATA_PLE_LAZY_COMPACT");
    impl_->lookahead_enabled = env_flag_eq1("STRATA_PLE_LOOKAHEAD");
    impl_->keep_demand_only = env_flag_eq1("STRATA_PLE_KEEPALIVE_DEMAND_ONLY");
    // DirectFile native AIO accepts up to 128 requests in one syscall; wide
    // submission stays opt-in (STRATA_PLE_WIDE_SUBMIT=1), default 32.
    impl_->submit_batch_limit = env_flag_eq1("STRATA_PLE_WIDE_SUBMIT") ? 128u : 32u;
#endif
    if (nopin_requested && !nopin_refusal.empty())
        std::fprintf(stderr, "PleReader: resident PLE unavailable (%s); falling back to DirectFile\n", nopin_refusal.c_str());
    if (!impl_->file.open(source, err)) {
        if (validated_source_fd >= 0) err += "; validated GGUF source: " + path;
        return false;
    }
#if defined(__linux__)
    if (impl_->compact_plan && env_flag_eq1("STRATA_PLE_SUBPAGE_READ")) {
        const uint32_t narrow = impl_->file.enable_subpage_reads();
        if (narrow >= 512 && narrow < PAGE && (narrow & (narrow - 1)) == 0)
            impl_->subpage_align = narrow;
    }
#endif
    if (impl_->file.sector_alignment() != PAGE) {
        err = "PleReader: direct I/O requires a 4096-byte sector or smaller";
        close();
        return false;
    }
    const uint64_t fsz = impl_->file.size();
    if (table_offset > fsz || total_bytes > fsz - table_offset) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->free_slots.clear();
    impl_->free_slots.reserve(max_inflight);
    // Never allocate on a completion path: a failed resize after wait()
    // would leave already reaped reads with no way to retire their slots.
    impl_->stats.read_us.reserve(LATENCY_RING);
    impl_->delayed.reserve(max_inflight);
    impl_->inflight.assign(max_inflight, Job{});
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    // Set once every slot is free: close() drains until max_inflight slots are back, so a failure above sees 0.
    impl_->max_inflight = max_inflight;
#if defined(__linux__)
    if (impl_->compact_streamed && max_inflight >= 8 && !impl_->subpage_align &&
        env_flag_eq1("STRATA_PLE_DENSE_READ")) {
        impl_->dense_slots.reset(new (std::nothrow) DenseSlots{});
        if (impl_->dense_slots) {
            for (uint32_t i = 0; i < max_inflight; ++i) {
                const uint32_t s = impl_->free_slots[i];
                impl_->dense_slots->position[s] = (uint16_t)i;
                impl_->dense_slots->free_mask[s / 32] |= 1u << (s % 32);
            }
        }
    }
#endif
    impl_->cache.init(cache_rows, row_bytes);
#if defined(__linux__)
    if (env_flag_eq1("STRATA_PLE_RETIRED_PAGES"))
        impl_->retired_pages.reset(new (std::nothrow) PleRetiredPages);
    if (env_flag_eq1("STRATA_PLE_JOIN_INFLIGHT")) {
        try { impl_->flight_join = std::make_unique<PleFlightJoin>(max_inflight); }
        catch (const std::bad_alloc&) { /* Optional: keep ordinary independent reads. */ }
    }
#endif
    impl_->error.clear();
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { strata::aux_cpus::pin_current_thread(); impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    open_guard.committed = true;
    return true;
} catch (const std::bad_alloc&) {
    close();
    err = "PleReader: insufficient memory for table or read queues";
    return false;
} catch (const std::length_error&) {
    close();
    err = "PleReader: requested cache or queue size is unsupported";
    return false;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.cancel_queued(); // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        // An open may fail after file.open but before the slot pool exists.
        // Delayed completions have also already left DirectFile's queue.
        size_t completed_cells = 0;
        for (const Completion& c : m.delayed) {
            if (c.tag < m.inflight.size()) completed_cells += m.inflight[(uint32_t)c.tag].io_cells;
        }
        while (m.free_slots.size() + completed_cells < m.inflight.size()) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n <= 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG && c[i].tag < m.inflight.size()) {
                    const uint32_t slot = (uint32_t)c[i].tag;
                    if (slot < m.inflight.size()) m.release_cells(slot, m.inflight[slot].io_cells);
                }
        }
    }
    m.file.close();
    m.dense_slots.reset();
    m.subpage_align = 0;
    m.compact_in_queue = false;
    m.compact_cursor = 0;
    m.flight_join.reset();    // only after all submitted reads have stopped using the slab
    m.retired_pages.reset();  // discard borrowed pointers before releasing their backing slab
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    free_nopin_ram(m.ram_table);
    m.ram_table = nullptr;
    m.ram_prefetch_ahead = 0;
    free_nopin_ram(m.cp2_table);
    m.cp2_table = nullptr;
    m.cp2_dim = 0;
    m.cp2_row_bytes = 0;
    std::vector<Job>().swap(m.queue);
    m.queue_head = 0;
    m.tickets.clear();
    m.tickets.shrink_to_fit();
    m.compact_ticket = 0;
    m.compact_out = nullptr;
    std::vector<uint64_t>().swap(m.compact_keys);
    std::vector<uint64_t>().swap(m.compact_sort);
    m.clear_lookahead();
    std::vector<uint64_t>().swap(m.lookahead_pages);
    std::vector<uint32_t>().swap(m.lookahead_keys);
    m.lookahead_raw.reset();
    m.lookahead_capacity = 0;
    std::vector<uint8_t>().swap(m.lookahead_valid);
    m.scratch_by_page.clear();
    std::vector<Job>().swap(m.scratch_jobs);
    m.delayed.clear();
    m.delayed.shrink_to_fit();
    m.inflight.clear();
    m.inflight.shrink_to_fit();
    m.free_slots.clear();
    m.free_slots.shrink_to_fit();
    m.cache.clear();
    m.table_offset = 0;
    m.n_rows = 0;
    m.max_inflight = 0;
    m.shared = false;
    m.threaded = false;
    m.stop = false;
    m.worker_waiting_io = false;
    m.keep_us = 0;
    m.keep_activity.clear(); m.last_read_us = 0;
    m.keep_demand_only = false;
    m.delay_us = 0;
}

bool PleReader::is_open() const {
    return impl_->cp2_table != nullptr || impl_->ram_table != nullptr || impl_->file.is_open();
}
bool PleReader::has_ram_table() const { return impl_->ram_table != nullptr; }
const uint8_t* PleReader::ram_row_ptr(uint32_t row) const {
    const Impl& m = *impl_;
    if (m.ram_table == nullptr || row >= m.n_rows) return nullptr;
    return m.ram_table + static_cast<size_t>(row) * m.row_bytes;
}
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

bool PleReader::prefetch_resident(const uint32_t* rows, size_t n) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();
    if (!m.ram_table || !m.error.empty() || !rows || n == 0 || n > 256) return false;
    const uint8_t* const base = m.ram_table;
    const uint64_t limit = m.n_rows;
    const uint32_t rb = m.row_bytes;
    const bool was_locked = lk.owns_lock();
    if (was_locked) lk.unlock();
    size_t hits = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t row = rows[i];
        if (row < limit) {
            prefetch_row_lines(base + static_cast<uint64_t>(row) * rb, rb);
            ++hits;
        }
    }
    if (was_locked) lk.lock();
    m.stats.requests += n;
    m.stats.cache_hits += hits;
    return true;
}

bool PleReader::decode_resident(const uint32_t* rows, size_t n, float* out, size_t dim, uint32_t rb,
                                float scale, void (*decode)(const uint8_t*, float, float*)) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();
    if (!m.ram_table || !m.error.empty() || !m.tickets.empty() || !rows || !out || !decode ||
        !n || n > UINT32_MAX || !dim || n > SIZE_MAX / sizeof(float) / dim ||
        !rb || rb != m.row_bytes || rb > PAGE) return false;
    // The staged path reads all IDs before writing floats. Keep that
    // behaviour when the source and destination overlap.
    const auto ids = reinterpret_cast<uintptr_t>(rows), dst = reinterpret_cast<uintptr_t>(out);
    if (dst >= ids ? dst - ids < n * sizeof(uint32_t) : ids - dst < n * dim * sizeof(float)) return false;
    // An absent ID has zero *encoded* bytes, not necessarily zero FP32 bits.
    alignas(64) static constexpr uint8_t absent[PAGE] = {};
    m.visit_ram(lk, rows, n, [&](size_t i, const uint8_t* src) {
        decode(src ? src : absent, scale, out + i * dim);
    });
    return true;
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw,
                                  const uint32_t* next_rows, size_t next_n, bool accept_hint) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    // Only a DirectFile worker can use keepalive. For that worker keep
    // tracking activity even while disabled: a later set_keepalive can
    // arm it against an already-active issue window.
    const double now = m.threaded ? now_us() : 0.0;
    const bool rearm = m.threaded && m.keep_activity.issue(now, m.keep_us, m.keep_window_us, m.keep_demand_only);
    m.tickets.push_back(TicketSlot{id, 0});
    // After a failed read the reader stays failed (`collect` reports `error` until the next `open`) and its worker has
    // parked (worker_loop). A ticket queued now would never be read and `collect` would wait for it for ever, so it
    // is not queued: it has no jobs, and `collect` returns the error at once.
    if (!m.error.empty()) {
        return Ticket{id};
    }
    // Errors are sticky: pump() will never submit work remaining on the
    // queue. Retire those jobs now, but never release an in-flight ticket
    // until its final read has finished writing into the caller's buffer.
    const auto reject = [&](const char* message) {
        m.error = message;
        m.cancel_queued();
        if (m.threaded) m.cv_done.notify_all();
        return Ticket{id};
    };
    if (!is_open()) return reject("PleReader: reader is not open");
    if (n > 0 && (rows == nullptr || out_raw == nullptr)) return reject("PleReader: null rows or output buffer");
    if (n > UINT32_MAX) return reject("PleReader: more than UINT32_MAX rows in one issue");
    if (m.row_bytes == 0 || n > (std::numeric_limits<size_t>::max)() / m.row_bytes)
        return reject("PleReader: requested byte span overflows size_t");
    if (m.lookahead_ready && (!accept_hint || n < 4096 || n > COMPACT_MAX_ROWS)) m.clear_lookahead();
    if (m.cp2_table != nullptr) {
        if (n == 0) return Ticket{id};
        const uint32_t rb = m.row_bytes, dim = m.cp2_dim;
        m.visit_resident(lk, rows, n, m.cp2_table, m.cp2_row_bytes, 8, [&](size_t i, const uint8_t* src) {
            uint8_t* dst = out_raw + i * rb;
            if (src) ple_cp2_dequantize_row(src, dim, reinterpret_cast<float*>(dst));
            else std::memset(dst, 0, rb);
        });
        return Ticket{id};
    }
    if (m.ram_table != nullptr) {
        if (n == 0) return Ticket{id};
        const uint32_t rb = m.row_bytes;
        m.visit_ram(lk, rows, n, [&](size_t i, const uint8_t* src) {
            if (src) std::memcpy(out_raw + i * rb, src, rb);
            else std::memset(out_raw + i * rb, 0, rb);
        });
        return Ticket{id};
    }
    // The common batches -- a decode step's 1..16 rows, the prefetch of PLE_N_HEADS = 16 -- are folded in a fixed stack
    // buffer: no hash table, no temporary job vector, sorted by page offset and merged in one pass straight into the
    // queue.  A batch above kStackMisses (a prompt chunk's thousands of rows) takes the general path below: a hash by page,
    // as before.  Measured, the sort of every miss loses to the hash there when many rows share a page, so the stack path is
    // kept to the size it wins at.  Nothing here outlives the call, so concurrent issuers (they hold m.mu when threaded)
    // share no scratch.
    struct PendingUses {
        PleFlightJoin* flight;
        PleFlightJoin::Stage stage{};
        ~PendingUses() { if (flight) flight->rollback(stage); }
    } joined{m.flight_join.get()};

    struct Unsubmitted {
        Impl& m;
        size_t old_queue;
        bool owned_compact;
        bool published = false;
        ~Unsubmitted() {
            if (published) return;
            // No pump has run under this issue's lock. Only appended
            // jobs (or a swapped-in formerly empty queue) can be new.
            while (m.queue.size() > old_queue) m.queue.pop_back();
            m.scratch_jobs.clear();
            if (!owned_compact) {
                m.compact_ticket = 0;
                m.compact_out = nullptr;
                m.compact_keys.clear();
                m.compact_in_queue = false;
                m.compact_cursor = 0;
                m.clear_lookahead();
            }
            m.tickets.pop_back();
        }
    } plan{m, m.queue.size(), m.compact_ticket != 0};
    uint32_t n_jobs = 0, n_joined = 0;
    const bool can_join = m.flight_join && m.flight_join->active();
    // Limit producers to bounded decode/prefetch windows, not cold
    // prefills. Assign at creation (the sort-and-swap path skips queue_page).
    const bool joinable = m.flight_join && n <= 256;
    // Both planners emit one sorted job per distinct starting page. Only
    // inspect the last job appended by THIS issue, never a previous ticket
    // or keepalive. Page 1 may already be covered by a straddling row.
    auto queue_page = [&](Job&& j) {
        if (m.pair_pages && n_jobs && j.length == PAGE) {
            Job& prev = m.queue.back();
            if (j.offset - prev.offset == PAGE) {
                prev.reserve_uses(2 + prev.extra_uses.size() + j.extra_uses.size());
                auto append = [&](Use u) {
                    u.in_page += PAGE;
                    prev.add_use(u);
                };
                append(j.inline_use);
                for (const Use& u : j.extra_uses) append(u);
                prev.length = 2 * PAGE;
                j = Job{};    // release the consumed scratch job's extra uses
                return;
            }
        }
        m.queue.push_back(std::move(j));
        ++n_jobs;
    };
    if (n <= kStackMisses) {
        Miss misses[kStackMisses];
        size_t n_miss = 0;
        const uint32_t rb = m.row_bytes;
        m.visit_direct_misses(rows, n, out_raw, can_join, joined.stage, n_joined,
                              [&](size_t i, uint32_t row, uint64_t at, uint8_t*) {
            const uint16_t in_page = uint16_t(at % PAGE);
            misses[n_miss++] = Miss{(at - in_page) | i, row, in_page,
                                    uint16_t(rb + in_page > PAGE ? 2 * PAGE : PAGE)};
        });
        if (n_miss > 1)
            std::sort(misses, misses + n_miss, [](const Miss& a, const Miss& b) {
                return a.page_order < b.page_order;
            });
        for (size_t k = 0; k < n_miss;) {
            const uint64_t first = misses[k].page();
            size_t end = k + 1;
            uint32_t length = misses[k].length;
            while (end < n_miss && misses[end].page() == first) {
                length = std::max(length, uint32_t(misses[end].length));
                ++m.stats.dedup_rows;
                ++end;
            }
            Job j;
            j.offset = first;
            j.length = length;
            j.ticket = id;
            j.joinable = joinable;
            j.reserve_uses(end - k);
            for (; k < end; ++k) j.add_use(Use{misses[k].row, misses[k].in_page, out_raw + misses[k].order() * rb});
            queue_page(std::move(j));
        }
    } else if (m.compact_plan && n >= 4096 && n <= COMPACT_MAX_ROWS && !m.compact_ticket) {
        n_jobs = m.plan_compact(id, rows, n, out_raw, next_rows, next_n, joined.stage, n_joined);
    } else {
        auto& by_page = m.scratch_by_page;                // aligned offset -> index in `jobs`
        // Reuse a drained queue's larger allocation on the next prompt.
        // In-flight reads already own their Jobs. Keep a live queue or a
        // paired transform separate until the new plan is complete.
        auto& jobs = m.scratch_jobs;
        jobs.clear();
        const bool empty_queue = m.queue.empty() && !m.pair_pages;
        if (empty_queue && jobs.capacity() < m.queue.capacity()) jobs.swap(m.queue);
        const uint32_t rb = m.row_bytes;
        m.visit_direct_misses(rows, n, out_raw, can_join, joined.stage, n_joined,
                              [&](size_t i, uint32_t row, uint64_t at, uint8_t* dst) {
            const uint32_t in_page = uint32_t(at % PAGE);
            const uint64_t first = at - in_page;
            const uint32_t length = rb + in_page > PAGE ? 2 * PAGE : PAGE;
            if (jobs.empty()) {
                // A warm prefill may need no I/O at all. Only build/clear
                // the page index on the first miss, sizing for rows left.
                const size_t est = std::min<size_t>(n - i, 4096u);
                by_page.reset(n - i);
                if (jobs.capacity() < est) jobs.reserve(est);
            }
            const size_t index = by_page.index(first, jobs);
            if (index != jobs.size()) {
                Job& j = jobs[index];
                j.length = std::max(j.length, length);
                j.add_use(Use{row, in_page, dst});
                ++m.stats.dedup_rows;
                return;
            }
            Job j;
            j.offset = first;
            j.length = length;
            j.ticket = id;
            j.joinable = joinable;
            j.add_use(Use{row, in_page, dst});
            jobs.push_back(std::move(j));
        });
        // Sorted by offset: prefill chunks then read the SSD in near-sequential order.
        auto* order = order_ple_jobs(jobs, by_page.slots, m.indexed_job_order);
        if (empty_queue && (!m.indexed_job_order || jobs.size() > 4096)) {
            if (order) permute_ple_jobs(jobs, order);
            n_jobs = static_cast<uint32_t>(jobs.size());
            m.queue.swap(jobs);  // transfer all uses in O(1), without a second full-size buffer
        } else {
            for (size_t i = 0; i < jobs.size(); ++i)
                queue_page(std::move(jobs[order ? order[i] : i]));
        }
    }
    // Every nonresident in-bounds row contributes at most one dependent
    // use or one primary job, so this fits in the validated row count.
    m.tickets.back().pending = n_jobs + n_joined;
    const auto publish_joins = [&]() noexcept {
        if (n_joined) {
            m.flight_join->commit(joined.stage, id, m.row_bytes);
            m.stats.joined_rows += n_joined;
        }
        joined.flight = nullptr;  // nothing for the guard to access after unlocking
    };
    const bool has_jobs = n_jobs > 0;
    if (has_jobs && m.threaded) m.keep_activity.demand(now);
    const bool wake_io = has_jobs && m.worker_waiting_io;
    if (m.threaded) {
        // Any backend can fail before posting its wake. Keep rollback
        // available until then, even without joins or dense reads.
        if (wake_io) m.file.wake();
        plan.published = true;
        publish_joins();
        lk.unlock();
        if (has_jobs ? !wake_io : rearm) m.cv_work.notify_one();
    } else {
        plan.published = true;
        try {
            if (!m.pump() && m.error.empty()) m.error = "PleReader: submit failed";
        } catch (...) {
            // A throwing backend may already own DMA slots. Stop it
            // before releasing the slab, even on the plain page path.
            if (joined.flight) joined.flight->rollback(joined.stage);
            joined.flight = nullptr;
            m.file.close();
            close();
            throw;
        }
        publish_joins();
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();
    TicketSlot* ts = m.find_ticket(t.id);
    if (ts == nullptr) { err = "PleReader: unknown ticket"; return false; }
    if (m.threaded) {
        if (ts->pending > 0) {
            m.cv_done.wait(lk, [&] {
                const TicketSlot* cur = m.find_ticket(t.id);
                return cur == nullptr || cur->pending == 0;
            });
            ts = m.find_ticket(t.id);
            if (ts == nullptr) { err = "PleReader: unknown ticket"; return false; }
        }
    } else {
        while (ts->pending > 0) {
            const bool drained = m.drain(-1);
            if (!drained && m.error.empty()) m.error = "PleReader: read failed";
            ts = m.find_ticket(t.id);
            if (ts == nullptr) { err = "PleReader: unknown ticket"; return false; }
        }
    }
    if (!m.error.empty()) { err = m.error; m.erase_ticket(ts); return false; }
    m.stats.wait_us += now_us() - start;
    m.erase_ticket(ts);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        const bool strict_zero_ssd = env_flag_eq1("STRATA_STRICT_ZERO_SSD");
        const double period_us = period_ms * 1000.0;
        const double window_us = window_s * 1e6;
        m.keep_us = !strict_zero_ssd && m.threaded && period_us > 0 && std::isfinite(period_us) ? period_us : 0.0;
        m.keep_window_us = window_us > 0 && std::isfinite(window_us) ? window_us : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us > 0 && std::isfinite(delay_us) ? delay_us : 0.0;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();                     // the worker may be counting a keep-alive read
    ReaderStats cleared;
    cleared.read_us.swap(m.stats.read_us);
    cleared.read_us.clear();   // keep bounded ring storage across requests
    m.stats = std::move(cleared);
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.shared) lk.lock();   // insert() updates used in the completion worker
    return m.cache.used;
}

}  // namespace strata::ngram
