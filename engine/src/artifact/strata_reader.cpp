// src/artifact/strata_reader.cpp - Native .strata v1.0 container reader (docs/FORMAT-SPEC.md §2)
// Reads both header layouts (4 KiB and 16 KiB aligned): strata_layout.hpp.
// Zen 5 / Linux NVMe read-only hardening: O_RDONLY | O_CLOEXEC, POSIX_FADV_SEQUENTIAL, MADV_HUGEPAGE,
// EINTR-safe pread, and strictly 0 B SSD writes.
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/strata_layout.hpp"

#include <zstd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::artifact {
namespace {

#if defined(_WIN32)
bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
    if (off > static_cast<uint64_t>((std::numeric_limits<__int64>::max)())) return false;
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
}
#else
bool pread_exact(int fd, void* dst, size_t bytes, uint64_t abs_offset) noexcept {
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

void advise_hugepage_buffer(void* ptr, size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t kHugeThresh = 2ULL << 20;
    if (ptr == nullptr || bytes < kHugeThresh) return;
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(ptr) + 4095u) & ~uintptr_t{4095u};
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~uintptr_t{4095u};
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
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    file_size_ = 0;
    manifest_json_.clear();
    experts_.clear();
    vram_load_order_.clear();
}

bool StrataFileReader::manifest_top_string(const char* key, std::string& out) const {
    return strata_manifest_top_value(manifest_json_, key, true, out);
}

bool StrataFileReader::manifest_top_uint(const char* key, uint64_t& out) const {
    std::string t;
    if (!strata_manifest_top_value(manifest_json_, key, false, t)) return false;
    if (t.empty() || t[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(t.c_str(), &end, 10);
    if (errno == ERANGE || end == t.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool StrataFileReader::is_vision_shard() const {
    if (hdr_.profile == StrataProfile::VisionShard) return true;
    std::string arch;
    return manifest_top_string("arch", arch) && arch == "inkling2_vision";
}

bool StrataFileReader::open(const std::string& path, std::string& err) {
    close();
    uint8_t frame[STRATA_PAGE_SIZE];
#if !defined(_WIN32)
    // Strictly read-only NVMe open (0 B SSD writes, FD_CLOEXEC).
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "Failed to open .strata file: " + path;
        return false;
    }
#if defined(POSIX_FADV_SEQUENTIAL)
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        err = "Failed to stat .strata file: " + path;
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (!pread_exact(fd, frame, STRATA_PAGE_SIZE, 0)) {
        ::close(fd);
        err = "Short read on .strata 4 KiB header frame";
        return false;
    }
    fp_ = ::fdopen(fd, "rb");
    if (!fp_) {
        ::close(fd);
        err = "Failed to wrap .strata file descriptor: " + path;
        return false;
    }
#else
    fp_ = std::fopen(path.c_str(), "rb");
    if (!fp_) {
        err = "Failed to open .strata file: " + path;
        return false;
    }
    if (std::fread(frame, 1, STRATA_PAGE_SIZE, fp_) != STRATA_PAGE_SIZE) {
        err = "Short read on .strata 4 KiB header frame";
        close();
        return false;
    }
    file_size_ = strata_file_size(fp_);
#endif
    if (!strata_parse_header_frame(frame, STRATA_PAGE_SIZE, file_size_, hdr_, err)) {
        close();
        return false;
    }

    // Decompress ZSTD Section 0 manifest
    std::vector<uint8_t> s0;
    if (!read_section(0, s0, err)) {
        close();
        return false;
    }
    if (!s0.empty()) {
        // A 16 KiB-layout Section 0 (Ling-3.2-Air) is the manifest's zstd frame followed by a skippable alignment frame
        // (magic 0x184D2A50..5F) that pads it to the page.  Decode only the first frame: the trailing one carries no data and
        // a zstd build that does not step over skippable frames in ZSTD_decompress would fail on it.  A buffer that is not a
        // zstd frame at all keeps the old path (and its error message).
        size_t first_frame = ZSTD_findFrameCompressedSize(s0.data(), s0.size());
        if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > s0.size()) first_frame = s0.size();
        s0.resize(first_frame);
        unsigned long long const rsize = ZSTD_getFrameContentSize(s0.data(), s0.size());
        if (rsize == ZSTD_CONTENTSIZE_ERROR) {
            err = "Section 0 manifest is not valid ZSTD";
            close();
            return false;
        }
        constexpr uint64_t kMaxManifestBytes = 64ULL << 20;
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            if (rsize > kMaxManifestBytes) {
                err = "Section 0 manifest exceeds 64 MiB safety limit";
                close();
                return false;
            }
            manifest_json_.resize(static_cast<size_t>(rsize));
            size_t const dsize = ZSTD_decompress(manifest_json_.data(), manifest_json_.size(), s0.data(), s0.size());
            if (ZSTD_isError(dsize)) {
                err = std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize);
                close();
                return false;
            }
            manifest_json_.resize(dsize);
        } else {
            // Streaming decompress fallback
            ZSTD_DCtx* dctx = ZSTD_createDCtx();
            if (!dctx) {
                err = "ZSTD_createDCtx failed";
                close();
                return false;
            }
            ZSTD_inBuffer in_b{s0.data(), s0.size(), 0};
            std::vector<char> chunk(1 << 20);
            size_t last_ret = 1;
            while (in_b.pos < in_b.size) {
                const size_t prev_pos = in_b.pos;
                ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
                last_ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
                if (ZSTD_isError(last_ret)) {
                    err = std::string("ZSTD stream decompress failed: ") + ZSTD_getErrorName(last_ret);
                    ZSTD_freeDCtx(dctx);
                    close();
                    return false;
                }
                if (out_b.pos > kMaxManifestBytes || manifest_json_.size() > kMaxManifestBytes - out_b.pos) {
                    err = "Section 0 manifest stream exceeds 64 MiB safety limit";
                    ZSTD_freeDCtx(dctx);
                    close();
                    return false;
                }
                manifest_json_.append(chunk.data(), out_b.pos);
                if (last_ret == 0) break;
                if (in_b.pos == prev_pos && out_b.pos == 0) {
                    err = "ZSTD stream decompress stalled without progress";
                    ZSTD_freeDCtx(dctx);
                    close();
                    return false;
                }
            }
            ZSTD_freeDCtx(dctx);
            if (last_ret != 0) {
                err = "Section 0 manifest ZSTD stream truncated";
                close();
                return false;
            }
        }
    }

    // Load Section 3 expert directory (and optional v1.1 vram_load_order priority table when section[3].flags & 1)
    if (hdr_.sections[3].byte_length > 0) {
        std::vector<uint8_t> s3;
        if (!read_section(3, s3, err)) {
            close();
            return false;
        }
        const bool has_vram_order = ((hdr_.sections[3].flags & 1u) != 0);
        // 4 KiB layout: the length is exact.  16 KiB layout: it is padded, the manifest says how many entries there are.
        const uint64_t manifest_n = (hdr_.layout == StrataLayout::Page16K) ? strata_manifest_expert_count(manifest_json_) : 0;
        size_t n = 0;
        if (!strata_section3_entry_count(hdr_, s3.size(), has_vram_order, manifest_n, n, err)) {
            close();
            return false;
        }
        if (has_vram_order) {
            constexpr size_t kEntryPlusOrder = sizeof(StrataExpertEntry) + sizeof(uint16_t);
            if (n > s3.size() / kEntryPlusOrder) {
                err = "Section 3 vram_load_order entry count exceeds section size";
                close();
                return false;
            }
            experts_.resize(n);
            vram_load_order_.resize(n);
            if (n > 0) {
                const size_t dir_bytes = n * sizeof(StrataExpertEntry);
                std::memcpy(experts_.data(), s3.data(), dir_bytes);
                std::memcpy(vram_load_order_.data(), s3.data() + dir_bytes, n * sizeof(uint16_t));
            }
        } else {
            // padded 16 KiB Section 3 of a manifest without a count (Hy4): the zero entries at its tail are padding, a real
            // entry always has a body
            if (hdr_.layout == StrataLayout::Page16K && manifest_n == 0) {
                static const uint8_t kZero[sizeof(StrataExpertEntry)] = {};
                while (n > 0 && std::memcmp(s3.data() + (n - 1) * sizeof(StrataExpertEntry), kZero, sizeof(kZero)) == 0) --n;
            }
            experts_.resize(n);
            if (n) std::memcpy(experts_.data(), s3.data(), n * sizeof(StrataExpertEntry));
        }
    }

    return true;
}

bool StrataFileReader::read_at(uint64_t abs_offset, void* dst, size_t bytes, std::string& err) const {
    if (!fp_) {
        err = "File not open";
        return false;
    }
    if (bytes == 0) return true;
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
    if (section_id >= STRATA_NUM_SECTIONS) {
        err = "Invalid section_id";
        return false;
    }
    const auto& sec = hdr_.sections[section_id];
    // a header whose lengths run past the file would ask for an allocation of that size: say so instead
    if (sec.byte_length > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        err = "Section " + std::to_string(section_id) + " size exceeds addressable memory";
        return false;
    }
    if (sec.byte_length != 0 && (sec.file_offset > file_size_ || sec.byte_length > file_size_ - sec.file_offset)) {
        err = "Section " + std::to_string(section_id) + " extends past the end of the file (truncated file?)";
        return false;
    }
    out.resize(static_cast<size_t>(sec.byte_length));
    if (sec.byte_length == 0) return true;
#if !defined(_WIN32)
    advise_hugepage_buffer(out.data(), out.size());
#endif
    return read_at(sec.file_offset, out.data(), out.size(), err);
}

bool StrataFileReader::read_expert_body(size_t dir_index, std::vector<uint8_t>& out, std::string& err) const {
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
    out.resize(e.body_bytes);
#if !defined(_WIN32)
    advise_hugepage_buffer(out.data(), out.size());
#endif
    return read_at(abs_off, out.data(), e.body_bytes, err);
}

}  // namespace strata::artifact
