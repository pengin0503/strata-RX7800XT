// src/ngram/hy4_engram_reader.cpp - 4-Module Native 8-Bit Engram (PLE) Reader for Hy4-Flash
#include "strata/ngram/hy4_engram_reader.hpp"
#include "strata/artifact/strata_reader.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define STRATA_HY4_ZEN5_X86 1
#endif

namespace strata::ngram {
namespace {

#if !defined(__linux__)
bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
    if (off > static_cast<uint64_t>((std::numeric_limits<__int64>::max)())) return false;
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    if (off > static_cast<uint64_t>((std::numeric_limits<off_t>::max)())) return false;
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}
#endif

inline bool env_flag_eq1(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

#if defined(__linux__)
// Strict read-only single-syscall pread with EINTR retry (0 B SSD writes, no stdio lock/seek overhead).
bool pread_full(int fd, void* dst, size_t len, uint64_t off) noexcept {
    if (len == 0u) return true;
    if (fd < 0 || dst == nullptr) return false;
    constexpr uint64_t kMaxOff = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (off > kMaxOff || static_cast<uint64_t>(len) > kMaxOff - off) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t got = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (got > 0) {
            done += static_cast<size_t>(got);
        } else if (got < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

void advise_ram_table_linux(void* p, size_t bytes) noexcept {
    if (p == nullptr || bytes < (2ull << 20)) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t pg = 4096u;
    if (addr > (std::numeric_limits<uintptr_t>::max)() - (pg - 1u) ||
        bytes > (std::numeric_limits<uintptr_t>::max)() - addr) return;
    const uintptr_t start = (addr + pg - 1u) & ~(pg - 1u);
    const uintptr_t end = (addr + bytes) & ~(pg - 1u);
    if (end <= start) return;
    const size_t len = static_cast<size_t>(end - start);
#ifdef MADV_HUGEPAGE
    (void) ::madvise(reinterpret_cast<void*>(start), len, MADV_HUGEPAGE);
#endif
#ifdef MADV_RANDOM
    (void) ::madvise(reinterpret_cast<void*>(start), len, MADV_RANDOM);
#endif
}
#endif

struct Fp8E4M3Lut {
    alignas(64) float v[256]{};
    Fp8E4M3Lut() {
        for (int b = 0; b < 256; ++b) {
            const int sign = (b >> 7) & 1;
            const int exp  = (b >> 3) & 0xF;
            const int man  = b & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(man) / 8.0f, -6);
            } else if (exp == 15 && man == 7) {
                val = 0.0f;  // NaN guard
            } else {
                val = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
            }
            v[b] = sign ? -val : val;
        }
    }
};
const Fp8E4M3Lut kFp8Lut{};

#if defined(STRATA_HY4_ZEN5_X86)
struct Hy4SimdCaps {
    bool avx512 = false;
    bool avx2   = false;
};

inline Hy4SimdCaps detect_hy4_simd_caps() noexcept {
    static const Hy4SimdCaps caps = [] {
        Hy4SimdCaps c{};
        if (__get_cpuid_max(0, nullptr) < 7u) return c;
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
        constexpr unsigned int kAvx512Need = (1u << 16) | (1u << 30) | (1u << 31);  // F | BW | VL
        c.avx512 = os_zmm && ((ebx & kAvx512Need) == kAvx512Need);
        return c;
    }();
    return caps;
}

// Zen 5 AVX-512 fast path: HY4_ENGRAM_ROW_DIM == 96 == 6 x 16 floats (fully unrolled, 0-ULP bit-exact).
__attribute__((target("avx512f,avx512bw,avx512vl")))
void decode_raw_row_avx512(const uint8_t raw[HY4_ENGRAM_ROW_BYTES], float* dst96) noexcept {
    static_assert(HY4_ENGRAM_ROW_DIM == 96, "decode_raw_row_avx512 assumes HY4_ENGRAM_ROW_DIM == 96");
    float scale = 0.0f;
    std::memcpy(&scale, raw, 4);
    const __m512 vs = _mm512_set1_ps(scale);
    const uint8_t* q = raw + 4;
    const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 0))));
    const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16))));
    const __m512 f2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 32))));
    const __m512 f3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 48))));
    const __m512 f4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 64))));
    const __m512 f5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 80))));
    _mm512_storeu_ps(dst96 + 0,  _mm512_mul_ps(f0, vs));
    _mm512_storeu_ps(dst96 + 16, _mm512_mul_ps(f1, vs));
    _mm512_storeu_ps(dst96 + 32, _mm512_mul_ps(f2, vs));
    _mm512_storeu_ps(dst96 + 48, _mm512_mul_ps(f3, vs));
    _mm512_storeu_ps(dst96 + 64, _mm512_mul_ps(f4, vs));
    _mm512_storeu_ps(dst96 + 80, _mm512_mul_ps(f5, vs));
}

__attribute__((target("avx2")))
void decode_raw_row_avx2(const uint8_t raw[HY4_ENGRAM_ROW_BYTES], float* dst96) noexcept {
    static_assert(HY4_ENGRAM_ROW_DIM == 96, "decode_raw_row_avx2 assumes HY4_ENGRAM_ROW_DIM == 96");
    float scale = 0.0f;
    std::memcpy(&scale, raw, 4);
    const __m256 vs = _mm256_set1_ps(scale);
    const uint8_t* q = raw + 4;
    for (uint32_t i = 0; i < 96u; i += 16u) {
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i))));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i + 8))));
        _mm256_storeu_ps(dst96 + i,     _mm256_mul_ps(f0, vs));
        _mm256_storeu_ps(dst96 + i + 8, _mm256_mul_ps(f1, vs));
    }
}
#endif

}  // namespace

float Hy4EngramReader::fp8_e4m3_to_f32(uint8_t b) noexcept {
    return kFp8Lut.v[b];
}

void Hy4EngramReader::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    sec4_offset_ = 0;
    std::memset(shard_sha256_, 0, sizeof(shard_sha256_));
    seed_index_.clear();
    seed_index_.shrink_to_fit();
    seed_rows_.clear();
    seed_rows_.shrink_to_fit();
    lru_keys_.clear();
    lru_keys_.shrink_to_fit();
    lru_ref_.clear();
    lru_ref_.shrink_to_fit();
    lru_data_.clear();
    lru_data_.shrink_to_fit();
    std::unordered_map<uint64_t, uint32_t>().swap(lru_map_);
    lru_cap_ = 0;
    lru_clock_ = 0;
}

bool Hy4EngramReader::open(
    const std::string& shard_path,
    const uint8_t* section2_seed,
    size_t section2_bytes,
    size_t lru_capacity_rows,
    std::string& err) {
    close();

    // Validate shard header & locate Section 4 (4 KiB page-framed Engram table)
    strata::artifact::StrataFileReader hdr_reader;
    if (!hdr_reader.open(shard_path, err)) return false;
    if (hdr_reader.header().profile != strata::artifact::StrataProfile::EngramShard) {
        err = "Expected EngramShard profile in " + shard_path;
        return false;
    }
    sec4_offset_ = hdr_reader.header().sections[4].file_offset;
    std::memcpy(shard_sha256_, hdr_reader.header().sections[4].sha256, 32);
    hdr_reader.close();

#if defined(__linux__)
    // Strict read-only NVMe open (0 B SSD writes) + POSIX_FADV_RANDOM to suppress wasteful page-cache read-ahead.
    const int fd = ::open(shard_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "Failed to open Engram shard: " + shard_path;
        return false;
    }
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    fp_ = ::fdopen(fd, "rb");
    if (!fp_) {
        ::close(fd);
        err = "Failed to open Engram shard stream: " + shard_path;
        return false;
    }
    (void) std::setvbuf(fp_, nullptr, _IONBF, 0);
#else
    fp_ = std::fopen(shard_path.c_str(), "rb");
    if (!fp_) {
        err = "Failed to open Engram shard: " + shard_path;
        return false;
    }
#endif

    try {
        // Parse optional 64 MiB Section 2 static seed table
        if (section2_seed && section2_bytes >= 64 && std::memcmp(section2_seed, "ENGR", 4) == 0) {
            uint32_t fmt_id = 0, n_rows = 0, row_b = 0;
            std::memcpy(&fmt_id, section2_seed + 4, 4);
            std::memcpy(&n_rows, section2_seed + 8, 4);
            std::memcpy(&row_b, section2_seed + 12, 4);
            // Verify seed SHA-256 matches the mounted shard (Cache Hit == Cache Miss invariant!)
            if (fmt_id == 8 && row_b == HY4_ENGRAM_ROW_BYTES &&
                std::memcmp(section2_seed + 16, shard_sha256_, 32) == 0) {
                constexpr size_t kMaxSeedRows = ((std::numeric_limits<size_t>::max)() - 127u) / (12u + HY4_ENGRAM_ROW_BYTES);
                if (static_cast<size_t>(n_rows) <= kMaxSeedRows) {
                    const size_t idx_bytes = static_cast<size_t>(n_rows) * 12u;
                    const size_t data_off = ((64u + idx_bytes + 63u) / 64u) * 64u;
                    const size_t data_bytes = static_cast<size_t>(n_rows) * HY4_ENGRAM_ROW_BYTES;
                    if (data_off <= section2_bytes && data_bytes <= section2_bytes - data_off) {
                        seed_index_.resize(n_rows);
                        bool slots_ok = true;
                        bool sorted = true;
                        for (uint32_t i = 0; i < n_rows; ++i) {
                            const uint8_t* p = section2_seed + 64 + static_cast<size_t>(i) * 12;
                            std::memcpy(&seed_index_[i].row_id, p, 8);
                            std::memcpy(&seed_index_[i].slot, p + 8, 4);
                            if (seed_index_[i].slot >= n_rows) {
                                slots_ok = false;
                                break;
                            }
                            if (i > 0 && seed_index_[i].row_id < seed_index_[i - 1].row_id) {
                                sorted = false;
                            }
                        }
                        if (slots_ok) {
                            if (!sorted) {
                                std::sort(seed_index_.begin(), seed_index_.end(),
                                          [](const SeedIdx& a, const SeedIdx& b) { return a.row_id < b.row_id; });
                            }
                            seed_rows_.assign(section2_seed + data_off, section2_seed + data_off + data_bytes);
#if defined(__linux__)
                            advise_ram_table_linux(seed_rows_.data(), seed_rows_.size());
#endif
                        } else {
                            seed_index_.clear();
                            seed_index_.shrink_to_fit();
                        }
                    }
                }
            }
        }

        if (lru_capacity_rows > 0) {
            if (lru_capacity_rows > static_cast<size_t>(UINT32_MAX) ||
                lru_capacity_rows > (std::numeric_limits<size_t>::max)() / HY4_ENGRAM_ROW_BYTES) {
                close();
                err = "Hy4EngramReader: lru_capacity_rows overflows index or byte range";
                return false;
            }
            lru_cap_ = lru_capacity_rows;
            lru_keys_.assign(lru_cap_, UINT64_MAX);
            lru_ref_.assign(lru_cap_, 0);
            lru_data_.resize(lru_cap_ * HY4_ENGRAM_ROW_BYTES);
            lru_map_.reserve(lru_cap_);
#if defined(__linux__)
            advise_ram_table_linux(lru_data_.data(), lru_data_.size());
#endif
        }
    } catch (const std::bad_alloc&) {
        close();
        err = "Hy4EngramReader: insufficient memory for seed or LRU cache";
        return false;
    }
    return true;
}

namespace {

template <typename SeedIdxT>
inline const uint8_t* find_seed_row_ptr(
    const std::vector<SeedIdxT>& seed_index,
    const std::vector<uint8_t>& seed_rows,
    uint64_t row_id) noexcept {
    const size_t n = seed_index.size();
    if (n == 0) return nullptr;
    // Branchless binary search over sorted seed_index (eliminates mispredicts on random 64 MiB seed probes).
    const SeedIdxT* base = seed_index.data();
    size_t len = n;
    while (len > 1) {
        const size_t half = len >> 1;
#if defined(STRATA_HY4_ZEN5_X86)
        _mm_prefetch(reinterpret_cast<const char*>(base + (half >> 1)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(base + half + (half >> 1)), _MM_HINT_T0);
#endif
        base += (base[half].row_id <= row_id) ? half : 0;
        len -= half;
    }
    if (base->row_id != row_id) return nullptr;
    if (static_cast<size_t>(base->slot) > seed_rows.size() / HY4_ENGRAM_ROW_BYTES) return nullptr;
    const size_t byte_off = static_cast<size_t>(base->slot) * HY4_ENGRAM_ROW_BYTES;
    if (byte_off > seed_rows.size() || seed_rows.size() - byte_off < HY4_ENGRAM_ROW_BYTES) return nullptr;
    return seed_rows.data() + byte_off;
}

}  // namespace

bool Hy4EngramReader::lookup_seed(uint64_t row_id, uint8_t out_raw[HY4_ENGRAM_ROW_BYTES]) const noexcept {
    if (out_raw == nullptr) return false;
    const uint8_t* p = find_seed_row_ptr(seed_index_, seed_rows_, row_id);
    if (!p) return false;
    std::memcpy(out_raw, p, HY4_ENGRAM_ROW_BYTES);
    return true;
}

void Hy4EngramReader::decode_raw_row(const uint8_t raw[HY4_ENGRAM_ROW_BYTES], float* dst96) const noexcept {
    if (raw == nullptr || dst96 == nullptr) return;
#if defined(STRATA_HY4_ZEN5_X86)
    const Hy4SimdCaps caps = detect_hy4_simd_caps();
    if (caps.avx512) {
        decode_raw_row_avx512(raw, dst96);
        return;
    }
    if (caps.avx2) {
        decode_raw_row_avx2(raw, dst96);
        return;
    }
#endif
    float scale = 0.0f;
    std::memcpy(&scale, raw, 4);
    const int8_t* q = reinterpret_cast<const int8_t*>(raw + 4);
    for (uint32_t i = 0; i < HY4_ENGRAM_ROW_DIM; ++i) {
        dst96[i] = static_cast<float>(q[i]) * scale;
    }
}

bool Hy4EngramReader::fetch_rows_f32(const uint64_t* global_row_ids, size_t n, float* out_f32, std::string& err) {
    if (!fp_) {
        err = "Hy4EngramReader not open";
        return false;
    }
    if (n == 0) return true;
    if (!global_row_ids || !out_f32) {
        err = "Hy4EngramReader: null input/output buffer";
        return false;
    }
    if (n > (std::numeric_limits<size_t>::max)() / (static_cast<size_t>(HY4_ENGRAM_ROW_DIM) * sizeof(float))) {
        err = "Hy4EngramReader: requested row count overflows output buffer size";
        return false;
    }
    struct Miss {
        uint64_t page_id;
        uint32_t in_page;
        size_t   out_idx;
        uint64_t row_id;
    };
    static thread_local std::vector<Miss> misses;
    struct MissScratchGuard {
        std::vector<Miss>& vec;
        ~MissScratchGuard() {
            vec.clear();
            if (vec.capacity() > 65536u) vec.shrink_to_fit();
        }
    } miss_guard{misses};
    misses.clear();
    if (misses.capacity() < n) misses.reserve(n);

    stats_.total_lookups += n;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t rid = global_row_ids[i];
        if (const uint8_t* seed_row = find_seed_row_ptr(seed_index_, seed_rows_, rid)) {
            ++stats_.seed_hits;
            decode_raw_row(seed_row, out_f32 + i * HY4_ENGRAM_ROW_DIM);
            continue;
        }
        if (lru_cap_ > 0) {
            auto it = lru_map_.find(rid);
            if (it != lru_map_.end()) {
                ++stats_.lru_hits;
                lru_ref_[it->second] = 1;
                decode_raw_row(lru_data_.data() + static_cast<size_t>(it->second) * HY4_ENGRAM_ROW_BYTES,
                               out_f32 + i * HY4_ENGRAM_ROW_DIM);
                continue;
            }
        }
        misses.push_back({rid / HY4_ENGRAM_ROWS_PER_PAGE,
                          static_cast<uint32_t>(rid % HY4_ENGRAM_ROWS_PER_PAGE),
                          i, rid});
    }

    if (misses.empty()) return true;

    // Strict 0-SSD safety: hoisted once outside the miss loop (never static-latched).
    if (env_flag_eq1("STRATA_STRICT_ZERO_SSD")) {
        err = "Hy4EngramReader: STRATA_STRICT_ZERO_SSD=1 forbids SSD page reads on cache miss";
        return false;
    }

    // Sort misses by physical 4 KiB page for sequential/deduplicated NVMe reads
    if (misses.size() > 1) {
        std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) { return a.page_id < b.page_id; });
    }

    alignas(4096) uint8_t page_buf[HY4_ENGRAM_PAGE_BYTES];
    uint64_t cur_page = UINT64_MAX;
#if defined(__linux__)
    const int fd = ::fileno(fp_);
    if (fd < 0) {
        err = "Hy4EngramReader: invalid file descriptor";
        return false;
    }
#endif

    for (const auto& m : misses) {
        if (m.page_id != cur_page) {
            if (m.page_id > (UINT64_MAX - sec4_offset_) / HY4_ENGRAM_PAGE_BYTES) {
                err = "Engram SSD page offset overflow at page " + std::to_string(m.page_id);
                return false;
            }
            const uint64_t off = sec4_offset_ + m.page_id * HY4_ENGRAM_PAGE_BYTES;
            if (off > static_cast<uint64_t>(INT64_MAX) - HY4_ENGRAM_PAGE_BYTES) {
                err = "Engram SSD page offset exceeds signed file offset range at page " + std::to_string(m.page_id);
                return false;
            }
#if defined(__linux__)
            if (!pread_full(fd, page_buf, HY4_ENGRAM_PAGE_BYTES, off)) {
                err = "Engram SSD 4 KiB page read failed at page " + std::to_string(m.page_id);
                return false;
            }
#else
            if (!seek_abs(fp_, off) ||
                std::fread(page_buf, 1, HY4_ENGRAM_PAGE_BYTES, fp_) != HY4_ENGRAM_PAGE_BYTES) {
                err = "Engram SSD 4 KiB page read failed at page " + std::to_string(m.page_id);
                return false;
            }
#endif
            cur_page = m.page_id;
            ++stats_.ssd_page_reads;
            stats_.ssd_bytes_read += HY4_ENGRAM_PAGE_BYTES;
        }
        const uint8_t* raw_row = page_buf + static_cast<size_t>(m.in_page) * HY4_ENGRAM_ROW_BYTES;
        decode_raw_row(raw_row, out_f32 + m.out_idx * HY4_ENGRAM_ROW_DIM);

        // Insert into clock-eviction LRU
        if (lru_cap_ > 0 && m.row_id != UINT64_MAX && lru_map_.find(m.row_id) == lru_map_.end()) {
            while (lru_ref_[lru_clock_]) {
                lru_ref_[lru_clock_] = 0;
                if (++lru_clock_ == lru_cap_) lru_clock_ = 0;
            }
            const uint32_t slot = static_cast<uint32_t>(lru_clock_);
            if (lru_keys_[slot] != UINT64_MAX) lru_map_.erase(lru_keys_[slot]);
            lru_keys_[slot] = m.row_id;
            lru_ref_[slot] = 1;
            std::memcpy(lru_data_.data() + static_cast<size_t>(slot) * HY4_ENGRAM_ROW_BYTES, raw_row, HY4_ENGRAM_ROW_BYTES);
            lru_map_.emplace(m.row_id, slot);
            if (++lru_clock_ == lru_cap_) lru_clock_ = 0;
        }
    }
    return true;
}

}  // namespace strata::ngram
