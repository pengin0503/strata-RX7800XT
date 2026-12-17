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
#include <memory>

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
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (ptr == nullptr || bytes < kHugeThresh || bytes > (std::numeric_limits<uintptr_t>::max)() - base) return;
    const uintptr_t p0 = (base + 4095u) & ~uintptr_t{4095u};
    const uintptr_t p1 = (base + bytes) & ~uintptr_t{4095u};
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
    hdr_ = {};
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
    auto fail = [&](std::string msg) -> bool {
        err = std::move(msg);
        close();
        return false;
    };

    uint8_t frame[STRATA_PAGE_SIZE];
#if !defined(_WIN32)
    // Strictly read-only NVMe open (0 B SSD writes, FD_CLOEXEC).
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail("Failed to open .strata file: " + path);
#if defined(POSIX_FADV_SEQUENTIAL)
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return fail("Failed to stat .strata file: " + path);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (!pread_exact(fd, frame, STRATA_PAGE_SIZE, 0)) {
        ::close(fd);
        return fail("Short read on .strata 4 KiB header frame");
    }
    fp_ = ::fdopen(fd, "rb");
    if (!fp_) {
        ::close(fd);
        return fail("Failed to wrap .strata file descriptor: " + path);
    }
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
    if (hdr_.sections[0].byte_length) {
        std::vector<uint8_t> s0;
        if (!read_section(0, s0, err)) {
            close();
            return false;
        }
        // 16 KiB-layout Section 0 may have a trailing skippable alignment frame; decode only the first frame.
        size_t first_frame = ZSTD_findFrameCompressedSize(s0.data(), s0.size());
        if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > s0.size()) first_frame = s0.size();
        s0.resize(first_frame);
        const unsigned long long rsize = ZSTD_getFrameContentSize(s0.data(), s0.size());
        if (rsize == ZSTD_CONTENTSIZE_ERROR) return fail("Section 0 manifest is not valid ZSTD");
        constexpr uint64_t kMaxManifestBytes = 64ULL << 20;
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            if (rsize > kMaxManifestBytes) return fail("Section 0 manifest exceeds 64 MiB safety limit");
            manifest_json_.resize(static_cast<size_t>(rsize));
            const size_t dsize = ZSTD_decompress(manifest_json_.data(), manifest_json_.size(), s0.data(), s0.size());
            if (ZSTD_isError(dsize)) return fail(std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize));
            manifest_json_.resize(dsize);
        } else {
            // Streaming decompress fallback (RAII dctx; loop until frame complete so buffered output flushes).
            std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
            if (!dctx) return fail("ZSTD_createDCtx failed");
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
                if (out_b.pos > kMaxManifestBytes || manifest_json_.size() > kMaxManifestBytes - out_b.pos) {
                    return fail("Section 0 manifest stream exceeds 64 MiB safety limit");
                }
                manifest_json_.append(chunk.data(), out_b.pos);
                if (last_ret == 0) break;
                if (in_b.pos == prev_pos && out_b.pos == 0) {
                    return fail(in_b.pos >= in_b.size ? "Section 0 manifest ZSTD stream truncated"
                                                      : "ZSTD stream decompress stalled without progress");
                }
            }
        }
    }

    // Section 3 stores the directory, optional v1.1 priority table and alignment padding.
    // Read the two arrays into their final storage, never a second full section-sized staging vector.
    const auto& sec = hdr_.sections[3];
    if (sec.byte_length) {
        if (sec.file_offset > file_size_ || sec.byte_length > file_size_ - sec.file_offset ||
            sec.byte_length > (std::numeric_limits<size_t>::max)())
            return fail("Section 3 extends past the file or addressable memory");
        const bool has_vram_order = (sec.flags & 1u) != 0;
        const uint64_t manifest_n = hdr_.layout == StrataLayout::Page16K ? strata_manifest_expert_count(manifest_json_) : 0;
        size_t n = 0;
        if (!strata_section3_entry_count(hdr_, sec.byte_length, has_vram_order, manifest_n, n, err)) {
            close();
            return false;
        }
        const size_t dir_bytes = n * sizeof(StrataExpertEntry);
        experts_.resize(n);
        if (!read_at(sec.file_offset, experts_.data(), dir_bytes, err)) {
            close();
            return false;
        }
        if (has_vram_order) {
            vram_load_order_.resize(n);
            if (!read_at(sec.file_offset + dir_bytes, vram_load_order_.data(), n * sizeof(uint16_t), err)) {
                close();
                return false;
            }
        } else if (hdr_.layout == StrataLayout::Page16K && !manifest_n) {
            const StrataExpertEntry zero{};
            while (!experts_.empty() && std::memcmp(&experts_.back(), &zero, sizeof(zero)) == 0) experts_.pop_back();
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
    // Advise THP before resize() faults pages via zero-initialization.
    out.reserve(needed);
#if !defined(_WIN32)
    advise_hugepage_buffer(out.data(), needed);
#endif
    out.resize(needed);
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
    const size_t needed = static_cast<size_t>(e.body_bytes);
    if (needed == 0) {
        out.clear();
        return true;
    }
    // Advise THP before resize() faults pages via zero-initialization.
    out.reserve(needed);
#if !defined(_WIN32)
    advise_hugepage_buffer(out.data(), needed);
#endif
    out.resize(needed);
    return read_at(abs_off, out.data(), e.body_bytes, err);
}

}  // namespace strata::artifact
