// src/artifact/strata_reader.cpp - Native .strata v1.0 container reader (docs/FORMAT-SPEC.md §2)
// Reads both header layouts (4 KiB and 16 KiB aligned): strata_layout.hpp.
// Zen 5 / Linux NVMe read-only hardening: O_RDONLY | O_CLOEXEC, POSIX_FADV_SEQUENTIAL, MADV_HUGEPAGE,
// EINTR-safe pread/preadv, single-pass O(1) manifest scalar index, and strictly 0 B SSD writes.
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/strata_layout.hpp"
#include "strata/platform/host_helpers.hpp"

#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace strata::artifact {
namespace {

struct ManifestTopEntry {
    bool is_string = false;
    bool is_uint = false;
    bool in_manifest_json = false;  // true => slice of manifest_json_ directly (zero-copy); false => slice of val_pool
    size_t str_offset = 0;
    size_t str_len = 0;
    uint64_t uint_val = 0;
};

struct ManifestIndex {
    std::string key_pool;
    std::string val_pool;
    std::unordered_map<std::string_view, ManifestTopEntry> entries;
    bool is_vision_arch = false;
};

struct ReaderIndexRegistry {
    std::shared_mutex mu;
    std::unordered_map<const StrataFileReader*, std::unique_ptr<ManifestIndex>> map;
    std::atomic<bool> alive{true};
    ~ReaderIndexRegistry() { alive.store(false, std::memory_order_release); }
};

ReaderIndexRegistry& index_registry() {
    static ReaderIndexRegistry reg;
    return reg;
}

// Single-pass O(N) top-level JSON scalar indexer with exact semantic parity to strata_manifest_top_value().
// Eliminates repeated O(N) manifest scans and per-lookup string heap churn across all models and quantizations.
std::unique_ptr<ManifestIndex> build_manifest_index(const std::string& json) {
    auto idx = std::make_unique<ManifestIndex>();
    const size_t n = json.size();
    if (n == 0) return idx;

    struct RawEntry {
        size_t key_off = 0;
        size_t key_len = 0;
        ManifestTopEntry val{};
    };
    std::vector<RawEntry> raw;
    raw.reserve(32);
    idx->key_pool.reserve(std::min<size_t>(n / 4u + 64u, 4096u));

    auto skip_string_no_copy = [&](size_t& p) -> bool {
        ++p;
        while (p < n && json[p] != '"') {
            if (json[p] == '\\' && p + 1 < n) p += 2;
            else ++p;
        }
        if (p == n) return false;
        ++p;
        return true;
    };

    auto parse_string_into = [&](size_t& p, std::string& dst, bool& had_escape, size_t& raw_start, size_t& raw_len) -> bool {
        ++p;
        raw_start = p;
        had_escape = false;
        const size_t scan_start = p;
        while (p < n && json[p] != '"') {
            if (json[p] == '\\' && p + 1 < n) {
                if (!had_escape) {
                    had_escape = true;
                    dst.append(json.data() + scan_start, p - scan_start);
                }
                dst.push_back(json[p + 1]);
                p += 2;
            } else {
                if (had_escape) dst.push_back(json[p]);
                ++p;
            }
        }
        if (p == n) return false;
        raw_len = p - raw_start;
        ++p;
        return true;
    };

    auto skip_ws = [&](size_t& p) {
        while (p < n && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    };

    size_t i = 0;
    int depth = 0;
    while (i < n) {
        const char c = json[i];
        if (c == '{' || c == '[') {
            ++depth;
            ++i;
        } else if (c == '}' || c == ']') {
            if (depth > 0) --depth;
            ++i;
        } else if (c == '"') {
            if (depth != 1) {
                if (!skip_string_no_copy(i)) break;
                continue;
            }
            const size_t k_off = idx->key_pool.size();
            bool k_esc = false;
            size_t k_raw_start = 0, k_raw_len = 0;
            if (!parse_string_into(i, idx->key_pool, k_esc, k_raw_start, k_raw_len)) {
                idx->key_pool.resize(k_off);
                break;
            }
            if (!k_esc) idx->key_pool.append(json.data() + k_raw_start, k_raw_len);
            const size_t k_len = idx->key_pool.size() - k_off;

            size_t j = i;
            skip_ws(j);
            if (j >= n || json[j] != ':') {
                // String value at depth 1, not a key; discard from key_pool.
                idx->key_pool.resize(k_off);
                continue;
            }
            ++j;
            skip_ws(j);
            if (j >= n) {
                idx->key_pool.resize(k_off);
                break;
            }

            ManifestTopEntry ent{};
            if (json[j] == '"') {
                const size_t v_off = idx->val_pool.size();
                bool v_esc = false;
                size_t v_raw_start = 0, v_raw_len = 0;
                if (!parse_string_into(j, idx->val_pool, v_esc, v_raw_start, v_raw_len)) {
                    idx->val_pool.resize(v_off);
                    idx->key_pool.resize(k_off);
                    break;
                }
                ent.is_string = true;
                if (!v_esc) {
                    ent.in_manifest_json = true;
                    ent.str_offset = v_raw_start;
                    ent.str_len = v_raw_len;
                } else {
                    ent.in_manifest_json = false;
                    ent.str_offset = v_off;
                    ent.str_len = idx->val_pool.size() - v_off;
                }
                i = j;
            } else if (json[j] >= '0' && json[j] <= '9') {
                size_t e = j;
                while (e < n && json[e] >= '0' && json[e] <= '9') ++e;
                size_t next = e;
                skip_ws(next);
                if (next < n && (json[next] == ',' || json[next] == '}')) {
                    if (e - j <= 20) {
                        uint64_t val = 0;
                        const auto [ptr, ec] = std::from_chars(json.data() + j, json.data() + e, val);
                        if (ec == std::errc() && ptr == json.data() + e) {
                            ent.is_uint = true;
                            ent.uint_val = val;
                        } else if (ec == std::errc::result_out_of_range) {
                            ent.is_uint = true;
                            ent.uint_val = UINT64_MAX;
                        }
                    } else {
                        ent.is_uint = true;
                        ent.uint_val = UINT64_MAX;
                    }
                }
                i = e;
            } else {
                // Object, array, boolean, null, or negative number: record presence so first-occurrence wins,
                // then let the main loop advance through nested structures from j.
                i = j;
            }
            raw.push_back(RawEntry{k_off, k_len, ent});
        } else {
            ++i;
        }
    }

    idx->entries.reserve(raw.size());
    for (const RawEntry& r : raw) {
        const std::string_view k(idx->key_pool.data() + r.key_off, r.key_len);
        idx->entries.try_emplace(k, r.val);
    }

    if (const auto it = idx->entries.find("arch"); it != idx->entries.end() && it->second.is_string) {
        const ManifestTopEntry& e = it->second;
        const std::string_view sv = e.in_manifest_json
                                        ? std::string_view(json.data() + e.str_offset, e.str_len)
                                        : std::string_view(idx->val_pool.data() + e.str_offset, e.str_len);
        idx->is_vision_arch = (sv == "inkling2_vision");
    }

    return idx;
}

uint64_t indexed_manifest_expert_count(const ManifestIndex& idx) noexcept {
    const auto it_nl = idx.entries.find("num_physical_layers");
    const auto it_ne = idx.entries.find("num_experts_per_layer");
    if (it_nl == idx.entries.end() || !it_nl->second.is_uint ||
        it_ne == idx.entries.end() || !it_ne->second.is_uint) {
        return 0;
    }
    const uint64_t nl = it_nl->second.uint_val;
    const uint64_t ne = it_ne->second.uint_val;
    if (nl == 0 || ne == 0 || nl > (1u << 20) || ne > (1u << 20)) return UINT64_MAX;
    return nl * ne;
}

#if defined(_WIN32)
bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
    if (off > static_cast<uint64_t>((std::numeric_limits<__int64>::max)())) return false;
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
}
#else
inline uintptr_t host_page_size() noexcept {
    static const uintptr_t pg = [] {
        const long ps = ::sysconf(_SC_PAGE_SIZE);
        if (ps > 0) {
            const uintptr_t u = static_cast<uintptr_t>(ps);
            if ((u & (u - 1u)) == 0u) return u;
        }
        return uintptr_t{4096u};
    }();
    return pg;
}

bool pread_exact(int fd, void* dst, size_t bytes, uint64_t abs_offset) noexcept {
    if (bytes == 0) return true;
    if (fd < 0 || dst == nullptr) return false;
    const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (abs_offset > max_off || static_cast<uint64_t>(bytes) > max_off - abs_offset) return false;
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, ptr + done, bytes - done, static_cast<off_t>(abs_offset + done));
        if (n > 0) {
            done += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

// Coalesced vectored pread (single syscall for contiguous multi-buffer reads like Section 3 + vram_load_order).
bool preadv_exact(int fd, struct iovec* iov, int iovcnt, uint64_t abs_offset) noexcept {
    if (fd < 0 || iovcnt < 0 || (iovcnt > 0 && iov == nullptr)) return false;
    size_t total = 0;
    for (int i = 0; i < iovcnt; ++i) {
        if (iov[i].iov_len > 0 && iov[i].iov_base == nullptr) return false;
        if (iov[i].iov_len > (std::numeric_limits<size_t>::max)() - total) return false;
        total += iov[i].iov_len;
    }
    if (total == 0) return true;
    const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (abs_offset > max_off || static_cast<uint64_t>(total) > max_off - abs_offset) return false;

    int cur = 0;
    size_t done = 0;
    while (cur < iovcnt) {
        if (iov[cur].iov_len == 0) {
            ++cur;
            continue;
        }
        const ssize_t n = ::preadv(fd, iov + cur, iovcnt - cur, static_cast<off_t>(abs_offset + done));
        if (n > 0) {
            size_t adv = static_cast<size_t>(n);
            done += adv;
            while (cur < iovcnt && adv > 0) {
                if (adv < iov[cur].iov_len) {
                    iov[cur].iov_base = static_cast<uint8_t*>(iov[cur].iov_base) + adv;
                    iov[cur].iov_len -= adv;
                    adv = 0;
                } else {
                    adv -= iov[cur].iov_len;
                    ++cur;
                }
            }
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

void advise_hugepage_buffer(void* ptr, size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t kHugeThresh = 2ULL << 20;
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (ptr == nullptr || bytes < kHugeThresh || bytes > (std::numeric_limits<uintptr_t>::max)() - base) return;
    const uintptr_t pg = host_page_size();
    const uintptr_t mask = pg - 1u;
    if (base > (std::numeric_limits<uintptr_t>::max)() - mask) return;
    const uintptr_t p0 = (base + mask) & ~mask;
    const uintptr_t p1 = (base + bytes) & ~mask;
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0), MADV_HUGEPAGE);
    }
#else
    (void) ptr;
    (void) bytes;
#endif
}
#endif

}  // namespace

void StrataFileReader::close() {
    auto& reg = index_registry();
    if (reg.alive.load(std::memory_order_acquire)) {
        std::unique_lock<std::shared_mutex> lk(reg.mu);
        reg.map.erase(this);
    }
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    file_size_ = 0;
    hdr_ = {};
    manifest_json_.clear();
    experts_.clear();
    vram_load_order_.clear();
}

bool StrataFileReader::manifest_top_string(const char* key, std::string& out) const {
    if (key == nullptr || manifest_json_.empty()) return false;
    auto& reg = index_registry();
    if (reg.alive.load(std::memory_order_acquire)) {
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (const auto rit = reg.map.find(this); rit != reg.map.end() && rit->second) {
            const ManifestIndex& idx = *rit->second;
            const auto it = idx.entries.find(std::string_view(key));
            if (it == idx.entries.end() || !it->second.is_string) return false;
            const ManifestTopEntry& e = it->second;
            if (e.in_manifest_json) out.assign(manifest_json_.data() + e.str_offset, e.str_len);
            else out.assign(idx.val_pool.data() + e.str_offset, e.str_len);
            return true;
        }
    }
    return strata_manifest_top_value(manifest_json_, key, true, out);
}

bool StrataFileReader::manifest_top_uint(const char* key, uint64_t& out) const {
    if (key == nullptr || manifest_json_.empty()) return false;
    auto& reg = index_registry();
    if (reg.alive.load(std::memory_order_acquire)) {
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (const auto rit = reg.map.find(this); rit != reg.map.end() && rit->second) {
            const ManifestIndex& idx = *rit->second;
            const auto it = idx.entries.find(std::string_view(key));
            if (it == idx.entries.end() || !it->second.is_uint) return false;
            out = it->second.uint_val;
            return true;
        }
    }
    std::string t;
    if (!strata_manifest_top_value(manifest_json_, key, false, t)) return false;
    if (t.empty() || t[0] == '-') return false;
    uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(t.data(), t.data() + t.size(), v);
    if (ec != std::errc() || ptr != t.data() + t.size()) return false;
    out = v;
    return true;
}

bool StrataFileReader::is_vision_shard() const {
    if (hdr_.profile == StrataProfile::VisionShard) return true;
    if (manifest_json_.empty()) return false;
    auto& reg = index_registry();
    if (reg.alive.load(std::memory_order_acquire)) {
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (const auto rit = reg.map.find(this); rit != reg.map.end() && rit->second) {
            return rit->second->is_vision_arch;
        }
    }
    std::string arch;
    return manifest_top_string("arch", arch) && arch == "inkling2_vision";
}

bool StrataFileReader::open(const std::string& path, std::string& err) {
    close();
    auto fail = [&](std::string msg) -> bool {
        err = std::move(msg);
        close();
        return false;
    };

    if (path.empty()) return fail("Failed to open .strata file: empty path");

    uint8_t frame[STRATA_PAGE_SIZE];
#if !defined(_WIN32)
    // Strictly read-only NVMe open (0 B SSD writes, FD_CLOEXEC).
    if (path.empty() || path.find('\0') != std::string::npos) return fail("Invalid .strata path");
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return fail("Failed to open .strata file: " + path);
#if defined(POSIX_FADV_SEQUENTIAL)
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return fail("Failed to stat .strata file: " + path);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (file_size_ < STRATA_PAGE_SIZE) {
        ::close(fd);
        return fail("Short read on .strata 4 KiB header frame");
    }
    if (!pread_exact(fd, frame, STRATA_PAGE_SIZE, 0)) {
        ::close(fd);
        return fail("Short read on .strata 4 KiB header frame");
    }
    fp_ = ::fdopen(fd, "rb");
    if (!fp_) {
        ::close(fd);
        return fail("Failed to wrap .strata file descriptor: " + path);
    }
    // All reads go through pread/preadv directly on fd; disable unused stdio heap buffering.
    (void) std::setvbuf(fp_, nullptr, _IONBF, 0);
#else
    fp_ = std::fopen(path.c_str(), "rb");
    if (!fp_) return fail("Failed to open .strata file: " + path);
    if (std::fread(frame, 1, STRATA_PAGE_SIZE, fp_) != STRATA_PAGE_SIZE) {
        return fail("Short read on .strata 4 KiB header frame");
    }
    file_size_ = strata_file_size(fp_);
#endif
    if (!strata_parse_header_frame(frame, STRATA_PAGE_SIZE, file_size_, hdr_, err)) {
        close();
        return false;
    }

    // Release compressed Section 0 before sizing the expert directory.
    std::unique_ptr<ManifestIndex> manifest_idx;
    if (hdr_.sections[0].byte_length) {
        // A bounded metadata inspection protects against compressed bombs.
        // The default is a budget, not a model/format limit. The operator can
        // deliberately raise it for larger vocabularies without changing code.
        constexpr uint64_t kDefaultManifestBytes = 64ULL << 20;
        const int requested_mib = strata::platform::parse_env_int("STRATA_MANIFEST_MAX_MIB", 0);
        const uint64_t configured = requested_mib > 0 ? uint64_t(requested_mib) << 20 : kDefaultManifestBytes;
        const uint64_t max_manifest = std::min<uint64_t>(configured, (std::numeric_limits<size_t>::max)() - STRATA_PAGE_SIZE_16K);
        const auto budget_error = [&](const char* what, uint64_t bytes, uint64_t budget) {
            return std::string("Section 0 ") + what + " " + std::to_string(bytes) +
                   " bytes exceeds inspection budget " + std::to_string(budget) +
                   " bytes (STRATA_MANIFEST_MAX_MIB)";
        };
        const uint64_t compressed_budget = max_manifest + STRATA_PAGE_SIZE_16K;
        if (hdr_.sections[0].byte_length > compressed_budget)
            return fail(budget_error("compressed manifest", hdr_.sections[0].byte_length, compressed_budget));
        std::vector<uint8_t> s0;
        if (!read_section(0, s0, err)) {
            close();
            return false;
        }
        // 16 KiB-layout Section 0 may have a trailing skippable alignment frame; decode only the first frame.
        size_t first_frame = ZSTD_findFrameCompressedSize(s0.data(), s0.size());
        if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > s0.size())
            return fail("Section 0 manifest has an invalid ZSTD frame");
        // Alignment permits only skippable frames after the manifest. Not
        // a second manifest frame or arbitrary bytes with a valid prefix.
        size_t tail = first_frame;
        while (tail < s0.size()) {
            if (s0.size() - tail < 8) return fail("Section 0 manifest has truncated alignment");
            const uint32_t magic = uint32_t(s0[tail]) | (uint32_t(s0[tail+1])<<8) |
                                   (uint32_t(s0[tail+2])<<16) | (uint32_t(s0[tail+3])<<24);
            if ((magic & 0xfffffff0U) != 0x184d2a50U) return fail("Section 0 manifest has unexpected trailing data");
            const size_t len = ZSTD_findFrameCompressedSize(s0.data()+tail,s0.size()-tail);
            if (ZSTD_isError(len) || !len || len > s0.size()-tail)
                return fail("Section 0 manifest has invalid alignment frame");
            tail += len;
        }
        s0.resize(first_frame);
        const unsigned long long rsize = ZSTD_getFrameContentSize(s0.data(), s0.size());
        if (rsize == ZSTD_CONTENTSIZE_ERROR) return fail("Section 0 manifest is not valid ZSTD");
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            if (rsize > max_manifest) return fail(budget_error("declared manifest", rsize, max_manifest));
            // Don't reserve a fabricated size beyond currently available physical RAM.
            const size_t free_ram = strata::platform::host_avail_ram_bytes();
            if (free_ram && rsize > free_ram)
                return fail("Section 0 declared manifest " + std::to_string(rsize) +
                            " bytes exceeds available physical RAM " + std::to_string(free_ram) + " bytes");
            manifest_json_.resize(static_cast<size_t>(rsize));
            const size_t dsize = ZSTD_decompress(manifest_json_.data(), manifest_json_.size(), s0.data(), s0.size());
            if (ZSTD_isError(dsize)) return fail(std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize));
            manifest_json_.resize(dsize);
        } else {
            // Streaming decompress fallback (RAII dctx; pre-reserve output to minimize realloc churn).
            std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
            if (!dctx) return fail("ZSTD_createDCtx failed");
            // An unknown-size frame must not declare a decompression
            // window larger than the manifest safety budget.
            unsigned window_log = 0;
            for (uint64_t value = max_manifest - 1; value; value >>= 1) ++window_log;
            const auto bounds = ZSTD_dParam_getBounds(ZSTD_d_windowLogMax);
            if (ZSTD_isError(bounds.error) ||
                ZSTD_isError(ZSTD_DCtx_setParameter(dctx.get(), ZSTD_d_windowLogMax,
                    std::clamp<int>(static_cast<int>(window_log), bounds.lowerBound, bounds.upperBound))))
                return fail("ZSTD manifest window limit could not be set");
            // Reserve a small initial buffer; a file-controlled compressed
            // size must not eagerly commit most of an explicitly large budget.
            const size_t est = s0.size() <= (max_manifest / 4u) ? (s0.size() * 4u) : static_cast<size_t>(max_manifest);
            manifest_json_.reserve(std::min<size_t>(std::max<size_t>(est, 4096u), 1u << 20));
            ZSTD_inBuffer in_b{s0.data(), s0.size(), 0};
            const size_t chunk_sz = ZSTD_DStreamOutSize() ? ZSTD_DStreamOutSize() : (64u << 10);
            std::vector<char> chunk(chunk_sz);
            size_t last_ret = 1;
            while (last_ret != 0) {
                const size_t prev_pos = in_b.pos;
                ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
                last_ret = ZSTD_decompressStream(dctx.get(), &out_b, &in_b);
                if (ZSTD_isError(last_ret)) {
                    return fail(std::string("ZSTD stream decompress failed: ") + ZSTD_getErrorName(last_ret));
                }
                if (out_b.pos > max_manifest || manifest_json_.size() > max_manifest - out_b.pos) {
                    return fail(budget_error("decoded manifest", uint64_t(manifest_json_.size()) + out_b.pos, max_manifest));
                }
                manifest_json_.append(chunk.data(), out_b.pos);
                if (last_ret == 0) break;
                if (in_b.pos == prev_pos && out_b.pos == 0) {
                    return fail(in_b.pos >= in_b.size ? "Section 0 manifest ZSTD stream truncated"
                                                      : "ZSTD stream decompress stalled without progress");
                }
            }
        }
        manifest_idx = build_manifest_index(manifest_json_);
    }

    // Section 3 stores the directory, optional v1.1 priority table and alignment padding.
    // Read the two arrays directly into their final storage (coalesced via preadv on Linux).
    const auto& sec = hdr_.sections[3];
    if (sec.byte_length) {
        if (sec.file_offset > file_size_ || sec.byte_length > file_size_ - sec.file_offset ||
            sec.byte_length > (std::numeric_limits<size_t>::max)())
            return fail("Section 3 extends past the file or addressable memory");
        const bool has_vram_order = (sec.flags & 1u) != 0;
        const uint64_t manifest_n = hdr_.layout == StrataLayout::Page16K
                                        ? (manifest_idx ? indexed_manifest_expert_count(*manifest_idx) : 0)
                                        : 0;
        size_t n = 0;
        if (!strata_section3_entry_count(hdr_, sec.byte_length, has_vram_order, manifest_n, n, err)) {
            close();
            return false;
        }
        if (n > (std::numeric_limits<size_t>::max)() / sizeof(StrataExpertEntry) ||
            (has_vram_order && n > (std::numeric_limits<size_t>::max)() / sizeof(uint16_t))) {
            return fail("Section 3 directory size overflow");
        }
        const size_t dir_bytes = n * sizeof(StrataExpertEntry);
        const size_t order_bytes = has_vram_order ? (n * sizeof(uint16_t)) : 0u;
        if (static_cast<uint64_t>(dir_bytes) > sec.byte_length ||
            static_cast<uint64_t>(order_bytes) > sec.byte_length - static_cast<uint64_t>(dir_bytes)) {
            return fail("Section 3 directory exceeds section bounds");
        }
        experts_.resize(n);
        if (has_vram_order) {
            vram_load_order_.resize(n);
            if (n > 0) {
#if !defined(_WIN32)
                struct iovec iov[2];
                iov[0].iov_base = experts_.data();
                iov[0].iov_len = dir_bytes;
                iov[1].iov_base = vram_load_order_.data();
                iov[1].iov_len = order_bytes;
                const int raw_fd = ::fileno(fp_);
                if (raw_fd < 0 || !preadv_exact(raw_fd, iov, 2, sec.file_offset)) {
                    return fail("Short read at offset " + std::to_string(sec.file_offset));
                }
#else
                if (!read_at(sec.file_offset, experts_.data(), dir_bytes, err) ||
                    !read_at(sec.file_offset + dir_bytes, vram_load_order_.data(), n * sizeof(uint16_t), err)) {
                    close();
                    return false;
                }
#endif
            }
        } else {
            if (dir_bytes > 0 && !read_at(sec.file_offset, experts_.data(), dir_bytes, err)) {
                close();
                return false;
            }
            if (hdr_.layout == StrataLayout::Page16K && !manifest_n) {
                const StrataExpertEntry zero{};
                while (!experts_.empty() && std::memcmp(&experts_.back(), &zero, sizeof(zero)) == 0) experts_.pop_back();
            }
        }
    }

    if (manifest_idx) {
        auto& reg = index_registry();
        if (reg.alive.load(std::memory_order_acquire)) {
            std::unique_lock<std::shared_mutex> lk(reg.mu);
            reg.map[this] = std::move(manifest_idx);
        }
    }

    return true;
}

bool StrataFileReader::read_at(uint64_t abs_offset, void* dst, size_t bytes, std::string& err) const {
    if (!fp_) {
        err = "File not open";
        return false;
    }
    if (abs_offset > file_size_ || bytes > file_size_ - abs_offset) {
        err = "Short read at offset " + std::to_string(abs_offset);
        return false;
    }
    if (bytes == 0) return true;
    if (dst == nullptr) {
        err = "Null destination buffer";
        return false;
    }
#if !defined(_WIN32)
    const int fd = ::fileno(fp_);
    if (fd < 0) {
        err = "Invalid file descriptor";
        return false;
    }
    if (!pread_exact(fd, dst, bytes, abs_offset)) {
        err = "Short read at offset " + std::to_string(abs_offset);
        return false;
    }
    return true;
#else
    if (!seek_abs(fp_, abs_offset)) {
        err = "Seek failed at offset " + std::to_string(abs_offset);
        return false;
    }
    if (std::fread(dst, 1, bytes, fp_) != bytes) {
        err = "Short read at offset " + std::to_string(abs_offset);
        return false;
    }
    return true;
#endif
}

bool StrataFileReader::read_section(uint32_t section_id, std::vector<uint8_t>& out, std::string& err) const {
    if (!fp_) {
        err = "File not open";
        return false;
    }
    if (section_id >= STRATA_NUM_SECTIONS) {
        err = "Invalid section_id";
        return false;
    }
    const auto& sec = hdr_.sections[section_id];
    if (sec.byte_length > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        err = "Section " + std::to_string(section_id) + " size exceeds addressable memory";
        return false;
    }
    if (sec.byte_length != 0 && (sec.file_offset > file_size_ || sec.byte_length > file_size_ - sec.file_offset)) {
        err = "Section " + std::to_string(section_id) + " extends past the end of the file (truncated file?)";
        return false;
    }
    const size_t needed = static_cast<size_t>(sec.byte_length);
    if (needed == 0) {
        out.clear();
        return true;
    }
    // Clear before reserve() so buffer reuse never copies stale bytes on reallocation; advise THP before fault.
    out.clear();
    out.reserve(needed);
#if !defined(_WIN32)
    advise_hugepage_buffer(out.data(), needed);
#endif
    out.resize(needed);
    if (!read_at(sec.file_offset, out.data(), out.size(), err)) {
        out.clear();
        return false;
    }
    return true;
}

bool StrataFileReader::read_expert_body(size_t dir_index, std::vector<uint8_t>& out, std::string& err) const {
    if (!fp_) {
        err = "File not open";
        return false;
    }
    if (dir_index >= experts_.size()) {
        err = "Expert directory index out of bounds";
        return false;
    }
    const auto& e = experts_[dir_index];
    const auto& s4 = hdr_.sections[4];
    if (e.body_offset > s4.byte_length || e.body_bytes > s4.byte_length - e.body_offset) {
        err = "Expert body extends past Section 4 bounds";
        return false;
    }
    if (e.body_offset > (std::numeric_limits<uint64_t>::max)() - s4.file_offset) {
        err = "Expert body file offset overflow";
        return false;
    }
    const uint64_t abs_off = s4.file_offset + e.body_offset;
    if (abs_off > file_size_ || static_cast<uint64_t>(e.body_bytes) > file_size_ - abs_off) {
        err = "Expert body extends past EOF";
        return false;
    }
    if (static_cast<uint64_t>(e.body_bytes) > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        err = "Expert body size exceeds addressable memory";
        return false;
    }
    const size_t needed = static_cast<size_t>(e.body_bytes);
    if (needed == 0) {
        out.clear();
        return true;
    }
    // Clear before reserve() so buffer reuse never copies stale bytes on reallocation; advise THP before fault.
    out.clear();
    out.reserve(needed);
#if !defined(_WIN32)
    advise_hugepage_buffer(out.data(), needed);
#endif
    out.resize(needed);
    if (!read_at(abs_off, out.data(), e.body_bytes, err)) {
        out.clear();
        return false;
    }
    return true;
}

}  // namespace strata::artifact
