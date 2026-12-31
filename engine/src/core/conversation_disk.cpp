// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Ported from XeStrata commits a9d3d94 and 63a651b with strict opt-in default OFF
// and hard mix-s 0-SSD invariant guard.
#include "strata/core/conversation_disk.hpp"
#include "conversation_checked.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/platform/thread_name.hpp"

#ifdef STRATA_HAVE_BLOSC2
#include <blosc2.h>
#endif

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <process.h>
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <system_error>
#include <thread>
#include <utility>

namespace strata::core {
namespace {
namespace fs = std::filesystem;
using conversation_detail::add;

constexpr char kMagic[4] = {'X', 'S', 'C', 'V'};
constexpr uint32_t kVersion = 1, kVersionLoop = 2;
constexpr uint8_t kCodecNone = 0, kCodecBlosc2 = 1;
constexpr size_t kChunk = ConversationBuffer::segment_bytes;
constexpr const char* kExtension = ".xsc";
constexpr uint64_t kMaxHeader = uint64_t{1} << 30;
constexpr uint64_t kMaxLayers = 4096;
constexpr uint64_t kFnvOffset = 14695981039346656037ull, kFnvPrime = 1099511628211ull;
constexpr size_t kStreamBufBytes = 1024u * 1024u;

const char* env_drive_temp() noexcept {
    const char* const cached = []() noexcept -> const char* {
        const char* v = std::getenv("STRATA_DRIVE_TEMP");
        return (v != nullptr && v[0] != '\0') ? v : nullptr;
    }();
    return cached;
}

bool conversation_keeps_images(const ConversationCheckpoint& old, const std::vector<int32_t>& ids,
                               const std::vector<ConversationImageKey>& images) {
    if (old.imgs.empty()) return true;
    if (old.imgs.back().start < 0) return false;
    const uint64_t start_u = static_cast<uint64_t>(old.imgs.back().start);
    if (start_u >= old.ids.size() || start_u >= ids.size()) return false;
    const size_t through = static_cast<size_t>(start_u) + 1;
    return old.imgs.size() <= images.size() && std::equal(old.imgs.begin(), old.imgs.end(), images.begin()) &&
           std::equal(old.ids.data(), old.ids.data() + through, ids.data());
}

bool conversation_chain_holds(const ConversationCheckpoint& c, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& images,
                              const std::vector<ConversationCheckpoint>& checkpoints) {
    if (c.ids == ids && c.imgs == images) return true;
    for (const auto& k : checkpoints) {
        if (k.ids == c.ids && k.imgs == c.imgs) return true;
    }
    return false;
}

// Secure 0700 cache directory creation with symlink rejection.
bool ensure_secure_cache_dir(const fs::path& dir, std::string& err) {
    if (dir.empty()) {
        err = "conversation disk cache directory path is empty";
        return false;
    }
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(dir, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) {
        err = "cannot stat " + dir.string() + ": " + ec.message();
        return false;
    }
    if (fs::exists(st)) {
        if (fs::is_symlink(st)) {
            err = dir.string() + " is a symbolic link, not a directory";
            return false;
        }
        if (!fs::is_directory(st)) {
            err = dir.string() + " is not a directory";
            return false;
        }
#if !defined(_WIN32)
        struct stat sb {};
        if (::lstat(dir.c_str(), &sb) != 0) {
            err = "cannot lstat " + dir.string() + ": " + std::strerror(errno);
            return false;
        }
        if (!S_ISDIR(sb.st_mode)) {
            err = dir.string() + " is not a directory";
            return false;
        }
        if ((sb.st_mode & 0077) != 0) (void) ::chmod(dir.c_str(), 0700);
#endif
        return true;
    }
    if (!fs::create_directories(dir, ec) || ec) {
        std::error_code check_ec;
        if (ec || !fs::is_directory(fs::symlink_status(dir, check_ec)) || check_ec) {
            err = "cannot create " + dir.string() + ": " + ec.message();
            return false;
        }
    }
#if !defined(_WIN32)
    if (::chmod(dir.c_str(), 0700) != 0) {
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
    }
#endif
    return true;
}

// Self-contained POSIX/C++17 atomic file writer (temp file -> seal header checksums -> atomic rename).
class AtomicStreamWriter {
public:
    AtomicStreamWriter() = default;
    ~AtomicStreamWriter() { abort(); }
    AtomicStreamWriter(const AtomicStreamWriter&) = delete;
    AtomicStreamWriter& operator=(const AtomicStreamWriter&) = delete;

    bool open(const fs::path& final_path, std::string& err) {
        abort();
        final_path_ = final_path;
        static std::atomic<uint64_t> seq{1};
        const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
#if !defined(_WIN32)
        const auto pid = static_cast<unsigned long long>(::getpid());
        tmp_path_ = final_path.parent_path() /
                    ("." + final_path.filename().string() + "." + std::to_string(pid) + "." +
                     std::to_string(id) + ".tmp");
        fd_ = ::open(tmp_path_.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            err = "cannot open temp file " + tmp_path_.string() + ": " + std::strerror(errno);
            tmp_path_.clear();
            return false;
        }
#else
        const auto pid = static_cast<unsigned long long>(::_getpid());
        tmp_path_ = final_path.parent_path() /
                    ("." + final_path.filename().string() + "." + std::to_string(pid) + "." +
                     std::to_string(id) + ".tmp");
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        const int wfd = ::_wopen(tmp_path_.c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY,
                                 _S_IREAD | _S_IWRITE);
        if (wfd < 0) {
            err = "cannot open temp file " + tmp_path_.string();
            tmp_path_.clear();
            return false;
        }
        fp_ = ::_fdopen(wfd, "wb+");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        if (fp_ == nullptr) {
            (void) ::_close(wfd);
            std::error_code rm_ec;
            fs::remove(tmp_path_, rm_ec);
            err = "cannot open temp file " + tmp_path_.string();
            tmp_path_.clear();
            return false;
        }
#endif
        if (!buf_ || buf_cap_ < kStreamBufBytes) {
            buf_.reset(new uint8_t[kStreamBufBytes]);
            buf_cap_ = kStreamBufBytes;
        }
        buf_used_ = 0;
        bytes_written_ = 0;
        return true;
    }

    bool write(const void* data, size_t n, std::string& err) {
        if (n == 0) return true;
        if (data == nullptr) {
            err = "null write buffer";
            return false;
        }
        const auto* p = static_cast<const uint8_t*>(data);
        if (n <= buf_cap_ - buf_used_) {
            std::memcpy(buf_.get() + buf_used_, p, n);
            buf_used_ += n;
            bytes_written_ += n;
            return true;
        }
        if (buf_used_ > 0) {
            const size_t fill = buf_cap_ - buf_used_;
            if (fill > 0 && n < buf_cap_) {
                std::memcpy(buf_.get() + buf_used_, p, fill);
                buf_used_ += fill;
                p += fill;
                n -= fill;
                bytes_written_ += fill;
            }
            if (!flush_buf(err)) return false;
        }
        if (n >= buf_cap_) {
            if (!write_all(p, n, err)) return false;
            bytes_written_ += n;
            return true;
        }
        if (n > 0) {
            std::memcpy(buf_.get(), p, n);
            buf_used_ = n;
            bytes_written_ += n;
        }
        return true;
    }

    uint64_t bytes_written() const noexcept { return bytes_written_; }
    bool used_direct() const noexcept { return false; }

    bool finish_and_publish(std::string& err, const void* patch_data, size_t patch_offset, size_t patch_len) {
        if (patch_len > 0 && patch_data == nullptr) {
            err = "null header seal buffer";
            abort();
            return false;
        }
        if (patch_offset > bytes_written_ || patch_len > bytes_written_ - patch_offset) {
            err = "header seal lies outside the written file";
            abort();
            return false;
        }
        if (!flush_buf(err)) {
            abort();
            return false;
        }
#if !defined(_WIN32)
        if (fd_ < 0) {
            err = "writer is not open";
            return false;
        }
        if (patch_data != nullptr && patch_len > 0) {
            const size_t max_off = static_cast<size_t>((std::numeric_limits<off_t>::max)());
            if (patch_offset > max_off || patch_len > max_off - patch_offset) {
                err = "header seal offset exceeds off_t range";
                abort();
                return false;
            }
            const auto* p = static_cast<const uint8_t*>(patch_data);
            size_t off = 0;
            while (off < patch_len) {
                const ssize_t w = ::pwrite(fd_, p + off, patch_len - off,
                                           static_cast<off_t>(patch_offset + off));
                if (w <= 0) {
                    if (w < 0 && errno == EINTR) continue;
                    err = "cannot seal header of " + tmp_path_.string() + ": " +
                          (w == 0 ? "short write" : std::strerror(errno));
                    abort();
                    return false;
                }
                off += static_cast<size_t>(w);
            }
        }
        const int close_rc = ::close(fd_);
        fd_ = -1;
        if (close_rc != 0) {
            err = "cannot close " + tmp_path_.string() + ": " + std::strerror(errno);
            std::error_code ec;
            fs::remove(tmp_path_, ec);
            tmp_path_.clear();
            return false;
        }
#else
        if (fp_ == nullptr) {
            err = "writer is not open";
            return false;
        }
        if (patch_data != nullptr && patch_len > 0) {
#if defined(_WIN32)
            const bool seek_ok =
                patch_offset <= static_cast<size_t>((std::numeric_limits<__int64>::max)()) &&
                _fseeki64(fp_, static_cast<__int64>(patch_offset), SEEK_SET) == 0;
#else
            const bool seek_ok =
                patch_offset <= static_cast<size_t>((std::numeric_limits<long>::max)()) &&
                std::fseek(fp_, static_cast<long>(patch_offset), SEEK_SET) == 0;
#endif
            if (!seek_ok || std::fwrite(patch_data, 1, patch_len, fp_) != patch_len) {
                err = "cannot seal header of " + tmp_path_.string();
                abort();
                return false;
            }
        }
        if (std::fclose(fp_) != 0) {
            fp_ = nullptr;
            err = "cannot close " + tmp_path_.string();
            std::error_code ec;
            fs::remove(tmp_path_, ec);
            tmp_path_.clear();
            return false;
        }
        fp_ = nullptr;
#endif
#if defined(_WIN32)
        if (!::MoveFileExW(tmp_path_.c_str(), final_path_.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            err = "cannot publish " + final_path_.string() + ": win32 error " +
                  std::to_string(static_cast<unsigned long>(::GetLastError()));
            std::error_code rm_ec;
            fs::remove(tmp_path_, rm_ec);
            tmp_path_.clear();
            return false;
        }
#else
        std::error_code ec;
        fs::rename(tmp_path_, final_path_, ec);
        if (ec) {
            err = "cannot publish " + final_path_.string() + ": " + ec.message();
            std::error_code rm_ec;
            fs::remove(tmp_path_, rm_ec);
            tmp_path_.clear();
            return false;
        }
#endif
        tmp_path_.clear();
        return true;
    }

    void abort() noexcept {
        buf_used_ = 0;
#if !defined(_WIN32)
        if (fd_ >= 0) {
            (void) ::close(fd_);
            fd_ = -1;
        }
#else
        if (fp_ != nullptr) {
            (void) std::fclose(fp_);
            fp_ = nullptr;
        }
#endif
        if (!tmp_path_.empty()) {
            std::error_code ec;
            fs::remove(tmp_path_, ec);
            tmp_path_.clear();
        }
    }

private:
    bool flush_buf(std::string& err) {
        if (buf_used_ == 0) return true;
        const bool ok = write_all(buf_.get(), buf_used_, err);
        buf_used_ = 0;
        return ok;
    }

    bool write_all(const uint8_t* p, size_t n, std::string& err) {
        if (n == 0) return true;
#if !defined(_WIN32)
        if (fd_ < 0) {
            err = "writer is not open";
            return false;
        }
        size_t off = 0;
        while (off < n) {
            const ssize_t w = ::write(fd_, p + off, n - off);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                err = "write failed for " + tmp_path_.string() + ": " +
                      (w == 0 ? "short write" : std::strerror(errno));
                return false;
            }
            off += static_cast<size_t>(w);
        }
        return true;
#else
        if (fp_ == nullptr) {
            err = "writer is not open";
            return false;
        }
        if (std::fwrite(p, 1, n, fp_) != n) {
            err = "write failed for " + tmp_path_.string();
            return false;
        }
        return true;
#endif
    }

#if !defined(_WIN32)
    int fd_ = -1;
#else
    std::FILE* fp_ = nullptr;
#endif
    fs::path tmp_path_;
    fs::path final_path_;
    std::unique_ptr<uint8_t[]> buf_;
    size_t buf_cap_ = 0;
    size_t buf_used_ = 0;
    uint64_t bytes_written_ = 0;
};

// Self-contained buffered POSIX/C++17 file reader.
class BufferedStreamReader {
public:
    BufferedStreamReader() = default;
    ~BufferedStreamReader() { close(); }
    BufferedStreamReader(const BufferedStreamReader&) = delete;
    BufferedStreamReader& operator=(const BufferedStreamReader&) = delete;

    bool open(const fs::path& path, std::string& err, bool header_only = false) {
        close();
#if !defined(_WIN32)
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            err = "cannot open " + path.string() + ": " + std::strerror(errno);
            return false;
        }
#if defined(POSIX_FADV_SEQUENTIAL)
        if (!header_only) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
#else
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        fp_ = ::_wfopen(path.c_str(), L"rb");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        if (fp_ == nullptr) {
            err = "cannot open " + path.string();
            return false;
        }
#endif
        const size_t want = header_only ? 16384u : kStreamBufBytes;
        if (!buf_ || buf_cap_ < want) {
            buf_.reset(new uint8_t[want]);
            buf_cap_ = want;
        }
        chunk_bytes_ = want;
        pos_ = 0;
        len_ = 0;
        eof_ = false;
        return true;
    }

    void advise_dontneed() const noexcept {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        if (fd_ >= 0) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }

    void close() noexcept {
#if !defined(_WIN32)
        if (fd_ >= 0) {
            (void) ::close(fd_);
            fd_ = -1;
        }
#else
        if (fp_ != nullptr) {
            (void) std::fclose(fp_);
            fp_ = nullptr;
        }
#endif
        pos_ = 0;
        len_ = 0;
        eof_ = false;
    }

    bool read_exact(void* dst, size_t n, std::string& err) {
        if (n == 0) return true;
        if (dst == nullptr) {
            err = "null read buffer";
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        size_t need = n;
        if (pos_ < len_) {
            const size_t take = (std::min)(need, len_ - pos_);
            std::memcpy(out, buf_.get() + pos_, take);
            pos_ += take;
            out += take;
            need -= take;
        }
        if (need >= chunk_bytes_) {
            return read_direct(out, need, err);
        }
        while (need > 0) {
            if (!refill(err)) return false;
            if (len_ == 0) {
                err = "unexpected EOF";
                return false;
            }
            const size_t take = (std::min)(need, len_ - pos_);
            std::memcpy(out, buf_.get() + pos_, take);
            pos_ += take;
            out += take;
            need -= take;
        }
        return true;
    }

    bool at_eof() {
        if (pos_ < len_) return false;
        if (eof_) return true;
        std::string ignore;
        if (!refill(ignore)) return false;
        return len_ == 0 && eof_;
    }

    bool used_direct() const noexcept { return false; }

private:
    bool read_direct(uint8_t* dst, size_t need, std::string& err) {
#if !defined(_WIN32)
        if (fd_ < 0) {
            err = "reader is not open";
            return false;
        }
        while (need > 0) {
            const ssize_t r = ::read(fd_, dst, need);
            if (r < 0) {
                if (errno == EINTR) continue;
                err = "read failed: " + std::string(std::strerror(errno));
                return false;
            }
            if (r == 0) {
                eof_ = true;
                err = "unexpected EOF";
                return false;
            }
            dst += static_cast<size_t>(r);
            need -= static_cast<size_t>(r);
        }
        return true;
#else
        if (fp_ == nullptr) {
            err = "reader is not open";
            return false;
        }
        const size_t got = std::fread(dst, 1, need, fp_);
        if (got < need) {
            if (std::ferror(fp_)) {
                err = "read failed";
                return false;
            }
            eof_ = true;
            err = "unexpected EOF";
            return false;
        }
        return true;
#endif
    }

    bool refill(std::string& err) {
        pos_ = 0;
        len_ = 0;
#if !defined(_WIN32)
        if (fd_ < 0) {
            err = "reader is not open";
            return false;
        }
        for (;;) {
            const ssize_t r = ::read(fd_, buf_.get(), chunk_bytes_);
            if (r < 0) {
                if (errno == EINTR) continue;
                err = "read failed: " + std::string(std::strerror(errno));
                return false;
            }
            len_ = static_cast<size_t>(r);
            if (len_ == 0) eof_ = true;
            return true;
        }
#else
        if (fp_ == nullptr) {
            err = "reader is not open";
            return false;
        }
        len_ = std::fread(buf_.get(), 1, chunk_bytes_, fp_);
        if (len_ == 0) {
            if (std::ferror(fp_)) {
                err = "read failed";
                return false;
            }
            eof_ = true;
        }
        return true;
#endif
    }

#if !defined(_WIN32)
    int fd_ = -1;
#else
    std::FILE* fp_ = nullptr;
#endif
    std::unique_ptr<uint8_t[]> buf_;
    size_t buf_cap_ = 0;
    size_t chunk_bytes_ = 0;
    size_t pos_ = 0;
    size_t len_ = 0;
    bool eof_ = false;
};

// FNV-1a over 64-bit words in four independent lanes.
class Hash {
public:
    void update(const void* data, size_t n) {
        if (n == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (pending_) {
            const size_t take = (std::min)(n, sizeof block_ - pending_);
            std::memcpy(block_ + pending_, p, take);
            pending_ += take;
            p += take;
            n -= take;
            if (pending_ < sizeof block_) return;
            mix(block_);
            pending_ = 0;
        }
        for (; n >= sizeof block_; p += sizeof block_, n -= sizeof block_) mix(p);
        if (n > 0) std::memcpy(block_, p, n);
        pending_ = n;
    }
    uint64_t digest() const {
        uint64_t h = kFnvOffset;
        for (uint64_t lane : lanes_) h = (h ^ lane) * kFnvPrime;
        for (size_t i = 0; i < pending_; ++i) h = (h ^ block_[i]) * kFnvPrime;
        h = (h ^ total_) * kFnvPrime;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
        return h ^ (h >> 31);
    }

private:
    void mix(const uint8_t* p) {
        for (size_t i = 0; i < 4; ++i) {
            uint64_t w = 0;
            std::memcpy(&w, p + 8 * i, 8);
            lanes_[i] = (lanes_[i] ^ w) * kFnvPrime;
        }
    }
    uint64_t lanes_[4] = {kFnvOffset, kFnvOffset ^ 1, kFnvOffset ^ 2, kFnvOffset ^ 3};
    uint8_t block_[32] = {};
    size_t pending_ = 0;
    uint64_t total_ = 0;
};

#if !defined(_WIN32)
struct StartAffinity {
    cpu_set_t set;
    bool ok;
    StartAffinity() noexcept {
        CPU_ZERO(&set);
        ok = sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0;
    }
};
const StartAffinity g_start_affinity;

void restore_start_affinity() noexcept {
    if (g_start_affinity.ok)
        pthread_setaffinity_np(pthread_self(), sizeof g_start_affinity.set, &g_start_affinity.set);
}
#else
void restore_start_affinity() noexcept {}
#endif

#ifdef STRATA_HAVE_BLOSC2
#if defined(_WIN32)
struct WideAffinity {
    WideAffinity() {}
};

int16_t blosc2_threads(bool background = false) {
    const int n = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 256);
    return static_cast<int16_t>(background ? std::clamp(n / 4, 1, 4) : n);
}
#else
class WideAffinity {
public:
    WideAffinity() {
        restore_ = g_start_affinity.ok && pthread_getaffinity_np(pthread_self(), sizeof saved_, &saved_) == 0 &&
                   pthread_setaffinity_np(pthread_self(), sizeof g_start_affinity.set, &g_start_affinity.set) == 0;
    }
    WideAffinity(const WideAffinity&) = delete;
    WideAffinity& operator=(const WideAffinity&) = delete;
    ~WideAffinity() { if (restore_) pthread_setaffinity_np(pthread_self(), sizeof saved_, &saved_); }

private:
    cpu_set_t saved_;
    bool restore_ = false;
};

int16_t blosc2_threads(bool background = false) {
    const int n = g_start_affinity.ok ? CPU_COUNT(&g_start_affinity.set)
                                      : static_cast<int>(std::thread::hardware_concurrency());
    const int all = std::clamp(n, 1, 256);
    return static_cast<int16_t>(background ? std::clamp(all / 4, 1, 4) : all);
}
#endif

struct Blosc2Context {
    blosc2_context* ctx = nullptr;
    Blosc2Context() = default;
    Blosc2Context(const Blosc2Context&) = delete;
    Blosc2Context& operator=(const Blosc2Context&) = delete;
    ~Blosc2Context() { if (ctx != nullptr) blosc2_free_ctx(ctx); }
};

void blosc2_once() {
    static const bool ready = (blosc2_init(), true);
    (void) ready;
}

int compress_chunk(Blosc2Context& c, const uint8_t* src, size_t len, int typesize, std::vector<uint8_t>& packed,
                   bool background = false) {
    if (c.ctx == nullptr) {
        blosc2_cparams cp = BLOSC2_CPARAMS_DEFAULTS;
        cp.compcode = BLOSC_ZSTD;
        cp.clevel = 1;
        cp.typesize = typesize;
        cp.nthreads = blosc2_threads(background);
        c.ctx = blosc2_create_cctx(cp);
    }
    const size_t need = len + BLOSC2_MAX_OVERHEAD;
    if (packed.size() < need) packed.resize(need);
    return c.ctx == nullptr ? -1
                            : blosc2_compress_ctx(c.ctx, src, static_cast<int32_t>(len), packed.data(),
                                                  static_cast<int32_t>(packed.size()));
}

bool decompress_chunk(Blosc2Context& c, const uint8_t* packed, uint64_t bytes, uint8_t* dst, size_t len) {
    if (bytes < BLOSC_MIN_HEADER_LENGTH || bytes > len + BLOSC2_MAX_OVERHEAD) return false;
    int32_t raw = 0, stored = 0, block = 0;
    if (blosc2_cbuffer_sizes(packed, &raw, &stored, &block) < 0 || static_cast<size_t>(raw) != len ||
        static_cast<uint64_t>(stored) != bytes)
        return false;
    if (c.ctx == nullptr) {
        blosc2_dparams dp = BLOSC2_DPARAMS_DEFAULTS;
        dp.nthreads = blosc2_threads();
        c.ctx = blosc2_create_dctx(dp);
    }
    return c.ctx != nullptr &&
           blosc2_decompress_ctx(c.ctx, packed, static_cast<int32_t>(bytes), dst, static_cast<int32_t>(len)) ==
               static_cast<int>(len);
}
#endif

struct Header {
    std::string fingerprint;
    bool cvec = true;
    uint64_t loop_tag = 0;
    std::array<int64_t, 18> geometry{};
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    struct Checkpoint { uint64_t tokens = 0, images = 0, used = 0; };
    std::vector<Checkpoint> checkpoints;
    uint64_t payload = 0, body_hash = 0;
};

template<class T> void put(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof v);
}

constexpr size_t kFrameHeaderOff = sizeof(kMagic) + sizeof(uint32_t) + sizeof(uint64_t);
constexpr size_t kFrameTrailerBytes = 2 * sizeof(uint64_t);  // body hash, then header hash

std::vector<uint8_t> build_prefix_frame(const Header& h, uint32_t version) {
    if (h.fingerprint.size() > (std::numeric_limits<uint32_t>::max)()) return {};
    size_t ids_bytes = 0, imgs_bytes = 0, ckpt_bytes = 0;
    if (!conversation_detail::product(ids_bytes, {h.ids.size(), sizeof(int32_t)}) ||
        !conversation_detail::product(imgs_bytes, {h.imgs.size(), sizeof(int64_t) + sizeof(uint64_t)}) ||
        !conversation_detail::product(ckpt_bytes, {h.checkpoints.size(), 3 * sizeof(uint64_t)})) {
        return {};
    }
    size_t length_sz = 0;
    const size_t fixed_len =
        sizeof(uint32_t) + sizeof(uint8_t) +
        (version == kVersionLoop ? sizeof(uint64_t) : 0) +
        h.geometry.size() * sizeof(int64_t) +
        sizeof(uint64_t) + sizeof(uint64_t) + sizeof(uint64_t) +
        sizeof(uint64_t) + sizeof(uint64_t);
    if (!add(length_sz, fixed_len) || !add(length_sz, h.fingerprint.size()) ||
        !add(length_sz, ids_bytes) || !add(length_sz, imgs_bytes) || !add(length_sz, ckpt_bytes) ||
        length_sz > kMaxHeader) {
        return {};
    }
    size_t reserve_sz = length_sz;
    if (!add(reserve_sz, kFrameHeaderOff) || !add(reserve_sz, sizeof(uint64_t))) return {};
    const uint64_t length = static_cast<uint64_t>(length_sz);
    std::vector<uint8_t> out;
    out.reserve(reserve_sz);
    out.insert(out.end(), kMagic, kMagic + sizeof(kMagic));
    put(out, version);
    put(out, length);
    put(out, static_cast<uint32_t>(h.fingerprint.size()));
    out.insert(out.end(), h.fingerprint.begin(), h.fingerprint.end());
    put(out, static_cast<uint8_t>(h.cvec));
    if (version == kVersionLoop) put(out, h.loop_tag);
    const auto* gp = reinterpret_cast<const uint8_t*>(h.geometry.data());
    out.insert(out.end(), gp, gp + h.geometry.size() * sizeof(int64_t));
    put(out, static_cast<uint64_t>(h.ids.size()));
    if (!h.ids.empty()) {
        const auto* ip = reinterpret_cast<const uint8_t*>(h.ids.data());
        out.insert(out.end(), ip, ip + h.ids.size() * sizeof(int32_t));
    }
    put(out, static_cast<uint64_t>(h.imgs.size()));
    for (const auto& k : h.imgs) { put(out, k.start); put(out, k.hash); }
    put(out, static_cast<uint64_t>(h.checkpoints.size()));
    for (const auto& c : h.checkpoints) { put(out, c.tokens); put(out, c.images); put(out, c.used); }
    put(out, h.payload);
    // The temp file is not published until the trailer is sealed.
    put(out, uint64_t{0});
    put(out, uint64_t{0});
    return out;
}

class Reader {
public:
    Reader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    template<class T> bool get(T& v) {
        if (sizeof v > n_ - at_) return false;
        std::memcpy(&v, p_ + at_, sizeof v);
        at_ += sizeof v;
        return true;
    }
    bool bytes(void* dst, size_t n) {
        if (n > n_ - at_) return false;
        if (n > 0) std::memcpy(dst, p_ + at_, n);
        at_ += n;
        return true;
    }
    size_t left() const { return n_ - at_; }

private:
    const uint8_t* p_;
    size_t n_, at_ = 0;
};

bool decode(const uint8_t* raw, size_t raw_len, uint32_t version, Header& h) {
    if (raw == nullptr && raw_len > 0) return false;
    Reader r(raw, raw_len);
    uint32_t fp = 0;
    uint8_t cvec = 0;
    uint64_t n = 0;
    if (!r.get(fp) || fp > r.left()) return false;
    h.fingerprint.resize(fp);
    if (!r.bytes(h.fingerprint.data(), fp) || !r.get(cvec) || cvec > 1) return false;
    h.cvec = cvec != 0;
    h.loop_tag = 0;
    if (version == kVersionLoop && !r.get(h.loop_tag)) return false;
    if (!r.bytes(h.geometry.data(), h.geometry.size() * sizeof(int64_t))) return false;
    if (!r.get(n) || n > r.left() / sizeof(int32_t)) return false;
    h.ids.resize(static_cast<size_t>(n));
    if (!h.ids.empty() && !r.bytes(h.ids.data(), h.ids.size() * sizeof(int32_t))) return false;
    if (!r.get(n) || n > r.left() / 16) return false;
    h.imgs.resize(static_cast<size_t>(n));
    for (auto& k : h.imgs) {
        if (!r.get(k.start) || !r.get(k.hash) || k.start < 0 ||
            static_cast<uint64_t>(k.start) >= h.ids.size()) {
            return false;
        }
    }
    if (!r.get(n) || n > r.left() / 24) return false;
    h.checkpoints.resize(static_cast<size_t>(n));
    for (auto& c : h.checkpoints) {
        if (!r.get(c.tokens) || !r.get(c.images) || !r.get(c.used) || c.tokens == 0 || c.tokens > h.ids.size() ||
            c.images > h.imgs.size() ||
            (c.images < h.imgs.size() && static_cast<uint64_t>(h.imgs[c.images].start) < c.tokens) ||
            (c.images > 0 && static_cast<uint64_t>(h.imgs[c.images - 1].start) >= c.tokens))
            return false;
    }
    return r.get(h.payload) && r.get(h.body_hash) && r.left() == 0 && !h.ids.empty();
}

std::vector<size_t> kept_checkpoints(const std::vector<ConversationCheckpoint>& all, size_t limit) {
    std::vector<size_t> order;
    if (all.empty() || limit == 0) return order;
    size_t deepest = 0, root = 0;
    for (size_t i = 1; i < all.size(); ++i) {
        if (all[i].ids.size() >= all[deepest].ids.size()) deepest = i;
        if (all[i].ids.size() < all[root].ids.size()) root = i;
    }
    order.reserve(all.size());
    order.push_back(deepest);
    if (root != deepest) order.push_back(root);
    std::vector<size_t> rest;
    if (all.size() > 2) rest.reserve(all.size() - 2);
    for (size_t i = 0; i < all.size(); ++i) if (i != deepest && i != root) rest.push_back(i);
    std::stable_sort(rest.begin(), rest.end(), [&](size_t a, size_t b) { return all[a].used > all[b].used; });
    order.insert(order.end(), rest.begin(), rest.end());
    if (order.size() > limit) order.resize(limit);
    std::sort(order.begin(), order.end());
    return order;
}

std::array<const std::vector<uint8_t>*, 5> state_parts(const ConversationCheckpoint& c) {
    return {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos};
}

struct Writer {
    AtomicStreamWriter* out = nullptr;
    std::string io_err;
    Hash hash;
    bool ok = true;
    bool compress = false;
    bool background = false;
    std::vector<uint8_t> stage, packed;
#ifdef STRATA_HAVE_BLOSC2
    Blosc2Context cctx[5];
#endif
    void write(const void* p, size_t n) {
        if (!ok || n == 0) return;
        ok = out->write(p, n, io_err);
        if (ok) hash.update(p, n);
    }
    template<class T> void value(const T& v) { write(&v, sizeof v); }
    bool compressing(size_t n, int typesize) const { return compress && typesize > 0 && n > 0; }
    void write_part_header(uint64_t n, uint8_t codec) {
        uint8_t hdr[sizeof(uint64_t) + sizeof(uint8_t)];
        std::memcpy(hdr, &n, sizeof(n));
        hdr[sizeof(n)] = codec;
        write(hdr, sizeof(hdr));
    }
    void part(const void* p, size_t n, int typesize = 0) {
        const uint8_t codec = compressing(n, typesize) ? kCodecBlosc2 : kCodecNone;
        write_part_header(static_cast<uint64_t>(n), codec);
        if (n == 0) return;
        if (codec == kCodecNone) {
            write(p, n);
            return;
        }
        for (size_t at = 0; at < n && ok; at += kChunk)
            chunk(static_cast<const uint8_t*>(p) + at, (std::min)(kChunk, n - at), typesize);
    }
    void part(const ConversationBuffer& b, int typesize = 0) {
        const size_t n = b.size();
        const uint8_t codec = compressing(n, typesize) ? kCodecBlosc2 : kCodecNone;
        write_part_header(static_cast<uint64_t>(n), codec);
        if (n == 0) return;
        if (codec == kCodecNone) {
            b.visit(0, n, [&](const uint8_t* p, size_t k, size_t) { write(p, k); return ok; });
            return;
        }
        for (size_t at = 0; at < n && ok; at += kChunk) {
            const size_t len = (std::min)(kChunk, b.size() - at);
            const uint8_t* src = nullptr;
            b.visit(at, len, [&](const uint8_t* p, size_t k, size_t) { if (k == len) src = p; return true; });
            if (src == nullptr) {
                stage.resize(len);
                ok = b.read(stage.data(), at, len);
                src = stage.data();
            }
            if (ok) chunk(src, len, typesize);
        }
    }
    void chunk(const uint8_t* src, size_t len, int typesize) {
        if (typesize < 1 || typesize > 4) {
            ok = false;
            return;
        }
#ifdef STRATA_HAVE_BLOSC2
        const int n = compress_chunk(cctx[typesize], src, len, typesize, packed, background);
        if (n <= 0) {
            ok = false;
            return;
        }
        value(static_cast<uint64_t>(n));
        write(packed.data(), static_cast<size_t>(n));
#else
        (void) src; (void) len; (void) typesize;
        ok = false;
#endif
    }
};

constexpr size_t kPartHeader = sizeof(uint64_t) + sizeof(uint8_t);
constexpr size_t kLayerHeader = sizeof(int32_t) + 6 * sizeof(int64_t);

struct FileReader {
    BufferedStreamReader* in = nullptr;
    std::string io_err;
    Hash hash;
    uint64_t left = 0;
    const char* why = nullptr;
    std::vector<uint8_t> stage, packed;
#ifdef STRATA_HAVE_BLOSC2
    Blosc2Context dctx;
#endif
    bool read(void* p, size_t n) {
        if (n == 0) return true;
        if (!in->read_exact(p, n, io_err)) return false;
        hash.update(p, n);
        return true;
    }
    template<class T> bool value(T& v) { return read(&v, sizeof v); }
    bool size(uint64_t& n, uint8_t& codec) {
        uint8_t hdr[kPartHeader];
        if (!read(hdr, sizeof(hdr))) return false;
        std::memcpy(&n, hdr, sizeof(n));
        codec = hdr[sizeof(n)];
        if (n > left || n > (std::numeric_limits<size_t>::max)()) return false;
        if (codec == kCodecBlosc2 && !conversation_disk_can_compress()) {
            why = "compressed, and this build has no c-blosc2";
            return false;
        }
        if (codec != kCodecNone && codec != kCodecBlosc2) return false;
        left -= n;
        return true;
    }
    bool part(std::vector<uint8_t>& v) {
        uint64_t n = 0;
        uint8_t codec = 0;
        if (!size(n, codec)) return false;
        if (n == 0) { v.clear(); return true; }
        v.resize(static_cast<size_t>(n));
        if (codec == kCodecNone) return read(v.data(), v.size());
        for (size_t at = 0; at < v.size(); at += kChunk)
            if (!chunk(v.data() + at, (std::min)(kChunk, v.size() - at))) return false;
        return true;
    }
    bool part(ConversationBuffer& b) {
        uint64_t n = 0;
        uint8_t codec = 0;
        if (!size(n, codec)) return false;
        if (n == 0) { b = {}; return true; }
        b.resize_for_overwrite(static_cast<size_t>(n));
        if (codec == kCodecNone) return b.visit(0, b.size(), [&](uint8_t* p, size_t k, size_t) { return read(p, k); });
        for (size_t at = 0; at < b.size(); at += kChunk) {
            const size_t len = (std::min)(kChunk, b.size() - at);
            uint8_t* dst = nullptr;
            b.visit(at, len, [&](uint8_t* p, size_t k, size_t) { if (k == len) dst = p; return true; });
            if (dst != nullptr) {
                if (!chunk(dst, len)) return false;
                continue;
            }
            stage.resize(len);
            if (!chunk(stage.data(), len)) return false;
            b.visit(at, len, [&](uint8_t* p, size_t k, size_t from) {
                if (k > 0) std::memcpy(p, stage.data() + (from - at), k);
                return true;
            });
        }
        return true;
    }
    bool chunk(uint8_t* dst, size_t len) {
#ifdef STRATA_HAVE_BLOSC2
        uint64_t bytes = 0;
        if (!value(bytes) || bytes < BLOSC_MIN_HEADER_LENGTH || bytes > len + BLOSC2_MAX_OVERHEAD) return false;
        packed.resize(static_cast<size_t>(bytes));
        return read(packed.data(), packed.size()) && decompress_chunk(dctx, packed.data(), bytes, dst, len);
#else
        (void) dst; (void) len;
        return false;
#endif
    }
};

std::string hex(uint64_t v) {
    char s[17];
    std::snprintf(s, sizeof s, "%016llx", static_cast<unsigned long long>(v));
    return s;
}

struct Found {
    fs::path path;
    fs::file_time_type time;
    uint64_t bytes = 0;
};

std::vector<Found> scan(const fs::path& dir, bool both = false) {
    std::vector<Found> out;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        const auto ext = it->path().extension();
        if (!it->is_regular_file(e) || (ext != kExtension && (!both || ext != kConversationPlainExtension))) continue;
        const auto time = it->last_write_time(e);
        const auto bytes = e ? 0 : it->file_size(e);
        if (!e) out.push_back({it->path(), time, bytes});
    }
    std::sort(out.begin(), out.end(), [](const Found& a, const Found& b) { return a.time < b.time; });
    return out;
}

bool read_header(BufferedStreamReader& r, Header& h, std::vector<uint8_t>& scratch) {
    uint8_t preamble[kFrameHeaderOff];
    uint32_t version = 0;
    uint64_t length = 0, stored = 0;
    std::string io_err;
    if (!r.read_exact(preamble, sizeof(preamble), io_err) || std::memcmp(preamble, kMagic, 4) != 0) return false;
    std::memcpy(&version, preamble + 4, sizeof(version));
    std::memcpy(&length, preamble + 8, sizeof(length));
    if ((version != kVersion && version != kVersionLoop) || length == 0 || length > kMaxHeader) return false;
    const size_t total = static_cast<size_t>(length) + sizeof(stored);
    scratch.resize(total);
    if (!r.read_exact(scratch.data(), total, io_err)) return false;
    std::memcpy(&stored, scratch.data() + length, sizeof(stored));
    Hash hash;
    hash.update(scratch.data(), static_cast<size_t>(length));
    return hash.digest() == stored && decode(scratch.data(), static_cast<size_t>(length), version, h);
}

bool read_header(BufferedStreamReader& r, Header& h) {
    std::vector<uint8_t> scratch;
    return read_header(r, h, scratch);
}

ConversationCheckpoint prefix_of(const Header& h, const Header::Checkpoint& c) {
    ConversationCheckpoint out;
    out.ids.assign(h.ids.begin(), h.ids.begin() + static_cast<std::ptrdiff_t>(c.tokens));
    out.imgs.assign(h.imgs.begin(), h.imgs.begin() + static_cast<std::ptrdiff_t>(c.images));
    out.used = c.used;
    return out;
}

} // namespace

bool conversation_disk_require_explicit_opt_in(const ConversationDiskOptions& options, std::string* reason) {
    if (!options.opt_in_enabled) {
        if (reason != nullptr) {
            *reason = "ConversationDisk disabled by default (opt_in_enabled=false; mix-s 0-SSD invariant guard)";
        }
        return false;
    }
    if (options.dir.empty() && env_drive_temp() == nullptr) {
        if (reason != nullptr) {
            *reason = "ConversationDisk requires an explicit directory or STRATA_DRIVE_TEMP (mix-s 0-SSD guard)";
        }
        return false;
    }
    return true;
}

bool ConversationDisk::require_explicit_opt_in(const ConversationDiskOptions& options, std::string* reason) {
    return conversation_disk_require_explicit_opt_in(options, reason);
}

bool ConversationDisk::require_explicit_opt_in(std::string* reason) const {
    std::lock_guard<std::mutex> lk(mu_);
    return conversation_disk_require_explicit_opt_in(options_, reason);
}

bool conversation_disk_can_compress() {
#ifdef STRATA_HAVE_BLOSC2
    return true;
#else
    return false;
#endif
}

bool conversation_compress(const void* src, size_t n, int typesize, std::vector<uint8_t>& out, bool background) {
    out.clear();
#ifdef STRATA_HAVE_BLOSC2
    if (typesize != 1 && typesize != 2 && typesize != 4) return false;
    if (n == 0) return true;
    if (src == nullptr) return false;
    blosc2_once();
    std::optional<WideAffinity> wide;
    if (!background) wide.emplace();
    thread_local Blosc2Context cctx[5];
    std::vector<uint8_t> packed;
    {
        const size_t n_chunks = (n - 1) / kChunk + 1;
        size_t hdr_bytes = 0, reserve_bytes = (std::min)(n, kChunk);
        if (conversation_detail::product(hdr_bytes, {n_chunks, sizeof(uint64_t)}) &&
            add(reserve_bytes, hdr_bytes)) {
            out.reserve(reserve_bytes);
        }
    }
    for (size_t at = 0; at < n; at += kChunk) {
        const size_t len = (std::min)(kChunk, n - at);
        const int k = compress_chunk(cctx[typesize], static_cast<const uint8_t*>(src) + at, len, typesize, packed,
                                     background);
        if (k <= 0) return false;
        const uint64_t bytes = static_cast<uint64_t>(k);
        const auto* b = reinterpret_cast<const uint8_t*>(&bytes);
        out.insert(out.end(), b, b + sizeof bytes);
        out.insert(out.end(), packed.begin(), packed.begin() + k);
    }
    return true;
#else
    (void) src; (void) n; (void) typesize; (void) background;
    return false;
#endif
}

bool conversation_decompress(const uint8_t* src, size_t stored, void* dst, size_t n) {
#ifdef STRATA_HAVE_BLOSC2
    if (n == 0) return stored == 0;
    if (src == nullptr || dst == nullptr) return false;
    blosc2_once();
    const WideAffinity wide;
    thread_local Blosc2Context dctx;
    size_t pos = 0;
    for (size_t at = 0; at < n; at += kChunk) {
        const size_t len = (std::min)(kChunk, n - at);
        uint64_t bytes = 0;
        if (stored - pos < sizeof bytes) return false;
        std::memcpy(&bytes, src + pos, sizeof bytes);
        pos += sizeof bytes;
        if (bytes > stored - pos || !decompress_chunk(dctx, src + pos, bytes, static_cast<uint8_t*>(dst) + at, len))
            return false;
        pos += static_cast<size_t>(bytes);
    }
    return pos == stored;
#else
    (void) src; (void) stored; (void) dst; (void) n;
    return false;
#endif
}

std::string conversation_file_identity(const std::string& path) {
    if (path.empty()) return "-";
    std::error_code ec;
    const fs::path p = fs::weakly_canonical(path, ec);
    if (ec) return "?" + path;
    auto stamp = [](const fs::path& file) {
        std::error_code e;
        const auto bytes = fs::file_size(file, e);
        if (e) return std::string("?");
        const auto time = fs::last_write_time(file, e);
        if (e) return std::string("?");
        return std::to_string(bytes) + "@" + std::to_string(static_cast<long long>(time.time_since_epoch().count()));
    };
    if (!fs::is_directory(p, ec)) return p.string() + ":" + stamp(p);
    std::vector<std::string> files;
    for (fs::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (it->is_regular_file(e)) files.push_back(it->path().filename().string() + ":" + stamp(it->path()));
    }
    if (ec) return "?" + p.string();
    std::sort(files.begin(), files.end());
    const std::string p_str = p.string();
    size_t out_len = p_str.size() + 3;
    for (const auto& f : files) out_len += f.size() + 1;
    std::string out;
    out.reserve(out_len);
    out.append(p_str);
    out.append("/{");
    for (const auto& f : files) { out.append(f); out.push_back(','); }
    out.push_back('}');
    return out;
}

ConversationDisk::~ConversationDisk() { close(); }

void ConversationDisk::close() {
    flush();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    std::lock_guard<std::mutex> lk(mu_);
    enabled_.store(false, std::memory_order_release);
    entries_.clear();
    entries_.shrink_to_fit();
    queue_.clear();
    queue_.shrink_to_fit();
    in_flight_.reset();
    finished_paths_.clear();
    finished_paths_.shrink_to_fit();
    queued_bytes_ = 0;
    folder_bytes_ = 0;
    stats_ = {};
    stop_ = false;
}

size_t ConversationDisk::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

size_t ConversationDisk::folder_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return folder_bytes_;
}

uint64_t ConversationDisk::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queued_bytes_;
}

ConversationDisk::Stats ConversationDisk::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.queued_bytes = queued_bytes_;
    return s;
}

ConversationDisk::PendingMeta ConversationDisk::make_meta(uint64_t job_id, const SavedConversation& image,
                                                          size_t max_checkpoints, size_t bytes) {
    PendingMeta m;
    m.job_id = job_id;
    m.live.ids = image.live.ids;
    m.live.imgs = image.live.imgs;
    const auto kept = kept_checkpoints(image.checkpoints, max_checkpoints);
    m.checkpoints.reserve(kept.size());
    for (size_t i : kept) {
        ConversationCheckpoint cp;
        cp.ids = image.checkpoints[i].ids;
        cp.imgs = image.checkpoints[i].imgs;
        cp.used = image.checkpoints[i].used;
        m.checkpoints.push_back(std::move(cp));
    }
    m.cvec = image.cvec;
    m.loop_tag = 0;
    m.bytes = bytes;
    return m;
}

bool ConversationDisk::open(ConversationDiskOptions options, std::string& error) {
    close();
    // Hard mix-s 0-SSD invariant guard: check BEFORE touching the filesystem at all.
    if (!require_explicit_opt_in(options, &error)) {
        std::lock_guard<std::mutex> lk(mu_);
        options_ = ConversationDiskOptions{};
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    if (options.compress && !conversation_disk_can_compress()) {
        error = "compression needs c-blosc2, which this build lacks";
        return false;
    }
    if (options.dir.empty()) {
        if (const char* env_dir = env_drive_temp()) {
            options.dir = fs::path(env_dir);
        }
    }
    if (!ensure_secure_cache_dir(options.dir, error)) return false;
    std::error_code ec;
    // A write cut short by a crash leaves its .tmp; nothing reads one.
    for (fs::directory_iterator it(options.dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        const bool old_tmp = name.size() > 8 && name.compare(name.size() - 8, 8, ".xsc.tmp") == 0;
        const bool new_tmp = !name.empty() && name[0] == '.' && name.size() > 4 &&
                             name.compare(name.size() - 4, 4, ".tmp") == 0;
        if (old_tmp || new_tmp) {
            std::error_code e;
            fs::remove(it->path(), e);
        }
    }
#ifdef STRATA_HAVE_BLOSC2
    blosc2_once();
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        options_ = std::move(options);
        enabled_.store(true, std::memory_order_release);
        expire_locked();
        auto found_files = scan(options_.dir);
        entries_.reserve(found_files.size());
        BufferedStreamReader reader;
        std::vector<uint8_t> header_scratch;
        std::string io_err;
        for (Found& found : found_files) {
            io_err.clear();
            if (!reader.open(found.path, io_err, /*header_only=*/true)) continue;
            Header h;
            const bool ok = read_header(reader, h, header_scratch);
            reader.close();
            if (!ok || h.fingerprint != options_.fingerprint) continue;
            Entry e;
            e.path = std::move(found.path);
            e.checkpoints.reserve(h.checkpoints.size());
            for (const auto& c : h.checkpoints) e.checkpoints.push_back(prefix_of(h, c));
            e.live.ids = std::move(h.ids);
            e.live.imgs = std::move(h.imgs);
            e.cvec = h.cvec;
            e.loop_tag = h.loop_tag;
            e.payload = static_cast<size_t>(h.payload);
            entries_.push_back(std::move(e));
        }
    }
    return true;
}

bool ConversationDisk::remove_file_locked(const fs::path& path) {
    std::error_code ec;
    const bool removed = fs::remove(path, ec);
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == path; }),
                   entries_.end());
    return removed;
}

size_t conversation_folder_expire(const fs::path& dir, std::chrono::seconds max_age, size_t budget, size_t& left,
                                  const std::function<void(const fs::path&)>& removed) {
    const auto now = fs::file_time_type::clock::now();
    size_t n = 0;
    left = 0;
    auto gone = [&](const fs::path& p) {
        std::error_code ec;
        if (!fs::remove(p, ec)) return false;
        if (removed) removed(p);
        ++n;
        return true;
    };
    auto scanned = scan(dir, true);
    std::vector<Found> kept;
    kept.reserve(scanned.size());
    for (Found& f : scanned) {
        if (max_age.count() > 0 && now - f.time > max_age && gone(f.path)) continue;
        const size_t fbytes = f.bytes > (std::numeric_limits<size_t>::max)()
                                  ? (std::numeric_limits<size_t>::max)()
                                  : static_cast<size_t>(f.bytes);
        if (!add(left, fbytes)) left = (std::numeric_limits<size_t>::max)();
        kept.push_back(std::move(f));
    }
    for (size_t i = 0; i < kept.size() && left > budget; ++i) {
        if (gone(kept[i].path)) {
            const size_t fbytes = kept[i].bytes > (std::numeric_limits<size_t>::max)()
                                      ? (std::numeric_limits<size_t>::max)()
                                      : static_cast<size_t>(kept[i].bytes);
            left = left >= fbytes ? left - fbytes : 0;
        }
    }
    return n;
}

bool conversation_folder_room(const fs::path& dir, uint64_t bytes, uint64_t min_free, std::string& error) {
    if (min_free == 0) return true;
    std::error_code ec;
    const fs::space_info s = fs::space(dir, ec);
    if (ec) {
        error = "cannot read the free disk space of " + dir.string() + ": " + ec.message();
        return false;
    }
    if (s.available < bytes || s.available - bytes < min_free) {
        error = "not enough disk space (" + std::to_string(bytes >> 20) + " MiB plus a reserve of " +
                std::to_string(min_free >> 20) + " MiB needed, " + std::to_string(s.available >> 20) + " MiB free)";
        return false;
    }
    return true;
}

size_t ConversationDisk::expire_locked() {
    if (!enabled_.load(std::memory_order_acquire)) return 0;
    return conversation_folder_expire(options_.dir, options_.max_age, options_.budget, folder_bytes_,
                                      [&](const fs::path& p) {
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == p; }),
                       entries_.end());
    });
}

size_t ConversationDisk::expire() {
    if (!enabled_.load(std::memory_order_acquire)) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return expire_locked();
}

void ConversationDisk::touch_path_locked(const fs::path& path) {
    auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == path; });
    if (it == entries_.end()) return;
    std::error_code ec;
    fs::last_write_time(it->path, fs::file_time_type::clock::now(), ec);
    if (it + 1 != entries_.end()) std::rotate(it, it + 1, entries_.end());
}

void ConversationDisk::touch(size_t index) {
    if (!enabled_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu_);
    Entry& e = entries_.at(index);
    std::error_code ec;
    fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);
    if (index + 1 < entries_.size()) {
        auto it = entries_.begin() + static_cast<std::ptrdiff_t>(index);
        std::rotate(it, it + 1, entries_.end());
    }
}

void ConversationDisk::touch(const Match& m) {
    if (!enabled_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!m.queued) {
        if (!m.path.empty()) {
            touch_path_locked(m.path);
        } else if (m.index < entries_.size()) {
            const fs::path p = entries_[m.index].path;
            touch_path_locked(p);
        }
        return;
    }
    for (const auto& [id, p] : finished_paths_) {
        if (id == m.job_id && !p.empty()) {
            touch_path_locked(p);
            return;
        }
    }
}

std::shared_ptr<const ConversationDiskOrigin> ConversationDisk::origin_path_locked(const fs::path& path) const {
    std::error_code ec;
    const auto modified = fs::last_write_time(path, ec);
    return ec ? nullptr : std::make_shared<ConversationDiskOrigin>(ConversationDiskOrigin{path, modified});
}

std::shared_ptr<const ConversationDiskOrigin> ConversationDisk::origin(size_t index) const {
    if (!enabled_.load(std::memory_order_acquire)) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    return origin_path_locked(entries_.at(index).path);
}

std::shared_ptr<const ConversationDiskOrigin> ConversationDisk::origin(const Match& m) const {
    if (!enabled_.load(std::memory_order_acquire)) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    if (!m.queued) {
        if (!m.path.empty()) return origin_path_locked(m.path);
        return m.index < entries_.size() ? origin_path_locked(entries_[m.index].path) : nullptr;
    }
    for (const auto& [id, p] : finished_paths_) {
        if (id == m.job_id && !p.empty()) return origin_path_locked(p);
    }
    return nullptr;
}

void ConversationDisk::discard_bad(const std::shared_ptr<const ConversationDiskOrigin>& origin) {
    if (!enabled_.load(std::memory_order_acquire) || !origin) return;
    const auto name = origin->path.filename().string();
    bool removed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::error_code ec;
        if (fs::last_write_time(origin->path, ec) != origin->modified || ec) return;
        removed = remove_file_locked(origin->path);
    }
    std::fprintf(stderr, "strata: non-finite logits: %s conversation checkpoint %s\n",
                 removed ? "deleted" : "dropped from the index but could not delete", name.c_str());
}

size_t ConversationDisk::load_bytes(size_t index) const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.at(index).payload;
}

size_t ConversationDisk::load_bytes(const Match& m) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!m.queued) {
        if (!m.path.empty()) {
            for (const auto& e : entries_) if (e.path == m.path) return e.payload;
        }
        return m.index < entries_.size() ? entries_[m.index].payload : 0;
    }
    // A pending queued job is moved out of RAM with 0 additional allocation.
    for (const auto& job : queue_) if (job.meta.job_id == m.job_id) return 0;
    if (in_flight_.has_value() && in_flight_->job_id == m.job_id) return in_flight_->bytes;
    for (const auto& [id, p] : finished_paths_) {
        if (id == m.job_id && !p.empty()) {
            for (const auto& e : entries_) if (e.path == p) return e.payload;
        }
    }
    return 0;
}

bool ConversationDisk::load_path_unlocked(const fs::path& path, SavedConversation& image, std::string& error) {
    if (!enabled_.load(std::memory_order_acquire)) {
        error = "ConversationDisk disabled (opt_in_enabled=false; mix-s 0-SSD guard)";
        return false;
    }
    BufferedStreamReader reader;
    auto reject = [&](const char* why) {
        reader.close();
        error = path.filename().string() + ": " + why + " (deleted)";
        std::lock_guard<std::mutex> lk(mu_);
        remove_file_locked(path);
        return false;
    };
    std::string io_err;
    if (!reader.open(path, io_err, /*header_only=*/false)) return reject("cannot open");
    Header h;
    if (!read_header(reader, h) || h.fingerprint != options_.fingerprint) return reject("unreadable header");
    {
        std::error_code sz_ec;
        const uint64_t fsz = fs::file_size(path, sz_ec);
        if (!sz_ec && !conversation_disk_can_compress() && h.payload > fsz) return reject("payload exceeds file size");
    }
#ifdef STRATA_HAVE_BLOSC2
    const WideAffinity wide;
#endif
    FileReader r;
    r.in = &reader;
    r.left = h.payload;
    SavedConversation out;
    out.geometry = h.geometry;
    out.cvec = h.cvec;
    out.checkpoints.reserve(h.checkpoints.size());
    for (const auto& c : h.checkpoints) out.checkpoints.push_back(prefix_of(h, c));
    out.live.ids = std::move(h.ids);
    out.live.imgs = std::move(h.imgs);
    auto one = [&](ConversationCheckpoint& c) {
        return r.part(c.gdn) && r.part(c.ple) && r.part(c.tails) && r.part(c.dead) && r.part(c.block_pos);
    };
    auto state = [&](ConversationCheckpoint& c) {
        bool good = one(c);
        c.stage_parts.resize(options_.stage_parts);
        for (auto& part : c.stage_parts) {
            part.ids = c.ids;
            part.imgs = c.imgs;
            good = good && one(part);
        }
        return good;
    };
    bool ok = state(out.live);
    for (auto& c : out.checkpoints) ok = ok && state(c);
    uint64_t layers = 0;
    ok = ok && r.value(layers) && layers <= kMaxLayers;
    if (ok) out.kv.resize(static_cast<size_t>(layers));
    for (auto& kv : out.kv) {
        static_assert(sizeof(kv.format) + 6 * sizeof(int64_t) == kLayerHeader);
        uint8_t lhdr[kLayerHeader];
        ok = ok && r.read(lhdr, sizeof(lhdr));
        if (!ok) break;
        std::memcpy(&kv.format, lhdr, sizeof(kv.format));
        int64_t dims[6] = {};
        std::memcpy(dims, lhdr + sizeof(kv.format), sizeof(dims));
        kv.cells = dims[0]; kv.heads = dims[1]; kv.head_dim = dims[2];
        kv.page_size = dims[3]; kv.pooled_rows = dims[4]; kv.idx_dim = dims[5];
        ok = r.part(kv.k) && r.part(kv.v) && r.part(kv.k_scale) && r.part(kv.v_scale) && r.part(kv.pooled);
        if (!ok) break;
    }
    if (!ok) return reject(r.why != nullptr ? r.why : "short or damaged body");
    if (r.left != 0 || !reader.at_eof()) return reject("unexpected length");
    if (r.hash.digest() != h.body_hash) return reject("checksum differs");
    last_io_direct_.store(reader.used_direct(), std::memory_order_release);
    reader.advise_dontneed();
    reader.close();
    image = std::move(out);
    return true;
}

bool ConversationDisk::load(size_t index, SavedConversation& image, std::string& error) {
    if (!enabled_.load(std::memory_order_acquire)) {
        error = "ConversationDisk disabled (opt_in_enabled=false; mix-s 0-SSD guard)";
        return false;
    }
    fs::path path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (index >= entries_.size()) {
            error = "conversation entry index out of range";
            return false;
        }
        path = entries_[index].path;
    }
    return load_path_unlocked(path, image, error);
}

bool ConversationDisk::load(const Match& m, SavedConversation& image, std::string& error) {
    if (!enabled_.load(std::memory_order_acquire)) {
        error = "ConversationDisk disabled (opt_in_enabled=false; mix-s 0-SSD guard)";
        return false;
    }
    if (!m.queued) {
        fs::path path = m.path;
        if (path.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            if (m.index >= entries_.size()) {
                error = "conversation entry no longer exists";
                return false;
            }
            path = entries_[m.index].path;
        }
        return load_path_unlocked(path, image, error);
    }
    fs::path published;
    {
        std::unique_lock<std::mutex> lk(mu_);
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if (it->meta.job_id == m.job_id) {
                image = std::move(it->image);
                const size_t bytes = it->meta.bytes;
                queue_.erase(it);
                queued_bytes_ = queued_bytes_ >= bytes ? queued_bytes_ - bytes : 0;
                stats_.queued_bytes = queued_bytes_;
                cv_.notify_all();
                return true;
            }
        }
        if (in_flight_.has_value() && in_flight_->job_id == m.job_id) {
            cv_.wait(lk, [&] { return !in_flight_.has_value() || in_flight_->job_id != m.job_id; });
        }
        for (const auto& [id, p] : finished_paths_) {
            if (id == m.job_id && !p.empty()) {
                published = p;
                break;
            }
        }
    }
    if (published.empty()) {
        error = "queued conversation is no longer available";
        return false;
    }
    return load_path_unlocked(published, image, error);
}

bool ConversationDisk::can_enqueue(size_t est_bytes, int64_t tokens, std::string* why) const {
    if (!enabled_.load(std::memory_order_acquire)) {
        if (why) *why = "ConversationDisk disabled (opt_in_enabled=false; mix-s 0-SSD guard)";
        return false;
    }
    if (options_.min_tokens > 0 && tokens < options_.min_tokens) {
        if (why) *why = "shorter than conversation-save-min-tokens";
        return false;
    }
    if (est_bytes > options_.budget) {
        if (why) *why = "exceeds the folder's budget";
        return false;
    }
    if (options_.queue_budget > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!conversation_queue_takes(queued_bytes_, est_bytes, options_.queue_budget)) {
            if (why) *why = "async disk queue full";
            return false;
        }
    }
    std::string room_err;
    if (!conversation_folder_room(options_.dir, est_bytes, options_.min_free, room_err)) {
        if (why) *why = std::move(room_err);
        return false;
    }
    return true;
}

bool ConversationDisk::enqueue(SavedConversation&& image, const char* why, std::string& error, bool flush_if_full) {
    if (!enabled_.load(std::memory_order_acquire)) {
        error = "ConversationDisk disabled (opt_in_enabled=false; mix-s 0-SSD guard)";
        return false;
    }
    if(!image.stage_images.empty()) {error="conversation_disk: stage images cannot be represented by this format";return false;}
    const int64_t tokens = static_cast<int64_t>(image.live.ids.size());
    if (options_.min_tokens > 0 && tokens < options_.min_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.skipped_short;
        error = "shorter than conversation-save-min-tokens (" + std::to_string(tokens) + " < " +
                std::to_string(options_.min_tokens) + ")";
        return false;
    }
    const size_t est_bytes = image.bytes();
    if (est_bytes > options_.budget) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.refused_budget;
        error = "the conversation (" + std::to_string(est_bytes >> 20) + " MiB) exceeds the folder's budget";
        return false;
    }
    auto run_sync = [&]() {
        const auto t0=std::chrono::steady_clock::now();size_t written=0;bool ok=false;
        try {
            if(options_.before_async_write)options_.before_async_write();
            ok=save_impl(image,/*background=*/false,written,nullptr,error);
        }catch(const std::exception& ex){error=ex.what();}
        catch(...){error="conversation_disk: unexpected exception in synchronous writer";}
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t files = 0, fbytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (ok) ++stats_.written; else ++stats_.failed;
            files = entries_.size();
            fbytes = folder_bytes_;
        }
        if(ok && options_.on_async_done) {
            try {options_.on_async_done(image.live.ids.size(),why?why:"",written,ms,files,fbytes,{});}
            catch(...) {}
        }
        return ok;
    };
    if (options_.queue_budget == 0) return run_sync();
    if (!conversation_folder_room(options_.dir, est_bytes, options_.min_free, error)) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.refused_volume;
        return false;
    }
    bool sync_fallback = false;
    {
        std::unique_lock<std::mutex> lk(mu_);
        for (auto it = queue_.begin(); it != queue_.end();) {
            const PendingMeta& m = it->meta;
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : m.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            const bool same = m.cvec == image.cvec && m.loop_tag == 0 &&
                              m.live.ids == image.live.ids && m.live.imgs == image.live.imgs;
            const bool superseded = m.cvec == image.cvec && m.loop_tag == 0 && deepest != nullptr &&
                                    conversation_keeps_images(m.live, image.live.ids, image.live.imgs) &&
                                    conversation_chain_holds(*deepest, image.live.ids, image.live.imgs,
                                                             image.checkpoints);
            if (same || superseded) {
                queued_bytes_ = queued_bytes_ >= m.bytes ? queued_bytes_ - m.bytes : 0;
                it = queue_.erase(it);
                continue;
            }
            ++it;
        }
        if (!conversation_queue_takes(queued_bytes_, est_bytes, options_.queue_budget)) {
            if (!flush_if_full) {
                ++stats_.refused_queue;
                stats_.queued_bytes = queued_bytes_;
                error = "async disk queue full (" + std::to_string(queued_bytes_ >> 20) + " / " +
                        std::to_string(options_.queue_budget >> 20) + " MiB)";
                return false;
            }
            cv_.wait(lk, [&] { return queue_.empty() && !in_flight_.has_value(); });
            if (!conversation_queue_takes(queued_bytes_, est_bytes, options_.queue_budget)) sync_fallback = true;
        }
        if (stop_ || !enabled_.load(std::memory_order_acquire)) {
            error = "conversation disk is closed";
            return false;
        }
        if (!sync_fallback) {
            const uint64_t job_id = next_job_id_++;
            PendingJob job;
            job.meta = make_meta(job_id, image, options_.checkpoints, est_bytes);
            job.image = std::move(image);
            job.why = why ? why : "";
            queued_bytes_ += est_bytes;
            queue_.push_back(std::move(job));
            ++stats_.queued;
            stats_.queued_bytes = queued_bytes_;
            if (!writer_.joinable()) {
                try {
                    writer_ = std::thread([this] { writer_loop(); });
                } catch (const std::exception&) {
                    image = std::move(queue_.back().image);
                    queue_.pop_back();
                    queued_bytes_ = queued_bytes_ >= est_bytes ? queued_bytes_ - est_bytes : 0;
                    if (stats_.queued > 0) --stats_.queued;
                    stats_.queued_bytes = queued_bytes_;
                    sync_fallback = true;
                }
            }
        }
    }
    if (sync_fallback) return run_sync();
    cv_.notify_one();
    return true;
}

void ConversationDisk::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return queue_.empty() && !in_flight_.has_value(); });
}

void ConversationDisk::writer_loop() {
    strata::platform::name_this_thread("strata-disk");
    restore_start_affinity();
    for (;;) {
        PendingJob job;
        size_t tokens=0,bytes=0;uint64_t job_id=0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) break;
            job = std::move(queue_.front());
            queue_.pop_front();
            tokens=job.meta.live.ids.size();bytes=job.meta.bytes;job_id=job.meta.job_id;
            in_flight_.emplace(std::move(job.meta));
        }
        const auto t0 = std::chrono::steady_clock::now();
        size_t written = 0;
        fs::path published;
        std::string err;
        bool ok = false;
        try {
            if(options_.before_async_write)options_.before_async_write();
            ok = save_impl(job.image, /*background=*/true, written, &published, err);
        } catch (const std::exception& ex) {
            err = ex.what();
        } catch (...) {
            err = "conversation_disk: unexpected exception in background writer";
        }
        std::string why = std::move(job.why);
        // Release host memory before publishing completion so flush() guarantees RAM is freed.
        job.image = SavedConversation{};
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t files = 0, fbytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queued_bytes_ = queued_bytes_ >= bytes ? queued_bytes_ - bytes : 0;
            stats_.queued_bytes = queued_bytes_;
            if (ok) {
                ++stats_.written;
                try {
                    finished_paths_.push_back({job_id,std::move(published)});
                    if(finished_paths_.size()>64)finished_paths_.pop_front();
                }catch(...) {
                    // The file is already published/indexed; a missing
                    // convenience job-ID receipt must not strand the queue.
                }
            } else {
                ++stats_.failed;
            }
            files = entries_.size();
            fbytes = folder_bytes_;
        }
        if(options_.on_async_done) {
            try {options_.on_async_done(tokens,why,written,ms,files,fbytes,ok?std::string{}:err);}
            catch(...) {} // notification failure is not writer failure; flush still completes
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            in_flight_.reset();
        }
        cv_.notify_all();
    }
}

bool ConversationDisk::save(const SavedConversation& image, size_t& written, std::string& error) {
    return save_impl(image, /*background=*/false, written, nullptr, error);
}

bool ConversationDisk::save_impl(const SavedConversation& image, bool background, size_t& written,
                                 fs::path* published_path, std::string& error) {
    written = 0;
    if (!enabled_.load(std::memory_order_acquire)) {
        error = "ConversationDisk disabled (opt_in_enabled=false; mix-s 0-SSD guard)";
        return false;
    }
    // Never serialize a partial device->host image or silently omit later
    // stage images. This legacy opt-in writer is not a fallback for an
    // unsupported parked-state format.
    if(!image.stage_images.empty()) {error="conversation_disk: stage images cannot be represented by this format";return false;}
    for(const auto& kv:image.kv) if(!kv.host_payload_ready()) {
        error="conversation_disk: background K/V transfer failed";return false;
    }
    image.wait_live();
    auto wait_state=[](const ConversationCheckpoint& c) {
        c.wait_gdn();for(const auto& part:c.stage_parts)part.wait_gdn();
    };
    wait_state(image.live);
    const auto kept = kept_checkpoints(image.checkpoints, options_.checkpoints);
    for(size_t i:kept)wait_state(image.checkpoints[i]);
    Header h;
    h.fingerprint = options_.fingerprint;
    h.cvec = image.cvec;
    h.loop_tag = 0;
    const uint32_t version = kVersion;
    h.geometry = image.geometry;
    h.ids = image.live.ids;
    h.imgs = image.live.imgs;
    if (h.ids.empty()) {
        error = "conversation has no tokens";
        return false;
    }
    size_t payload = 0, body = 0;
    auto count_one = [&](const ConversationCheckpoint& c) {
        for (const auto* p : state_parts(c))
            if (!add(payload, p->size()) || !add(body, kPartHeader)) return false;
        return true;
    };
    auto count_state = [&](const ConversationCheckpoint& c) {
        if (c.stage_parts.size() != options_.stage_parts) return false;
        bool good = count_one(c);
        for (const auto& part : c.stage_parts) good = good && part.stage_parts.empty() && count_one(part);
        return good;
    };
    if (image.live.stage_parts.size() != options_.stage_parts) {
        error = "the conversation's layer-split parts differ from the folder's";
        return false;
    }
    bool sized = count_state(image.live) && add(body, sizeof(uint64_t));
    h.checkpoints.reserve(kept.size());
    for (size_t i : kept) {
        const auto& c = image.checkpoints[i];
        if (c.ids.empty() || c.ids.size() > h.ids.size() || !std::equal(c.ids.begin(), c.ids.end(), h.ids.begin())) {
            error = "a checkpoint is not a prefix of the conversation";
            return false;
        }
        size_t images = 0;
        while (images < h.imgs.size() && static_cast<uint64_t>(h.imgs[images].start) < c.ids.size()) ++images;
        h.checkpoints.push_back({c.ids.size(), images, c.used});
        sized = sized && count_state(c);
    }
    for (const auto& kv : image.kv) {
        for (const ConversationBuffer* b : {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled})
            sized = sized && add(payload, b->size()) && add(body, kPartHeader);
        sized = sized && add(body, kLayerHeader);
    }
    sized = sized && add(body, payload);
    h.payload = payload;
    std::vector<uint8_t> prefix_frame = build_prefix_frame(h, version);
    size_t total = prefix_frame.size();
    if (!sized || prefix_frame.empty() || !add(total, body)) {
        error = "conversation size overflow";
        return false;
    }
    if (total > options_.budget) {
        error = "the conversation (" + std::to_string(total >> 20) + " MiB) exceeds the folder's budget";
        return false;
    }
    if (!conversation_folder_room(options_.dir, total, options_.min_free, error)) return false;
    Hash name;
    name.update(options_.fingerprint.data(), options_.fingerprint.size());
    name.update(h.ids.data(), h.ids.size() * sizeof(int32_t));
    for (const auto& k : h.imgs) {
        const uint64_t pair[2] = {static_cast<uint64_t>(k.start), k.hash};
        name.update(pair, sizeof(pair));
    }
    const uint8_t cvec = static_cast<uint8_t>(h.cvec);
    name.update(&cvec, 1);
    fs::path path = options_.dir / (hex(name.digest()) + kExtension);
    AtomicStreamWriter dw;
    if (!dw.open(path, error)) return false;
#ifdef STRATA_HAVE_BLOSC2
    std::optional<WideAffinity> wide;
    if (options_.compress && !background) wide.emplace();
#endif
    Writer w;
    w.out = &dw;
    w.compress = options_.compress;
    w.background = background;
    w.ok = dw.write(prefix_frame.data(), prefix_frame.size(), w.io_err);
    auto write_one = [&](const ConversationCheckpoint& c) {
        w.part(c.gdn.data(), c.gdn.size(), sizeof(float));
        for (const auto* p : state_parts(c))
            if (p != &c.gdn) w.part(p->data(), p->size());
    };
    auto write_state = [&](const ConversationCheckpoint& c) {
        write_one(c);
        for (const auto& part : c.stage_parts) write_one(part);
    };
    write_state(image.live);
    for (size_t i : kept) write_state(image.checkpoints[i]);
    w.value(static_cast<uint64_t>(image.kv.size()));
    for (const auto& kv : image.kv) {
        static_assert(sizeof(kv.format) + 6 * sizeof(int64_t) == kLayerHeader);
        uint8_t lhdr[kLayerHeader];
        std::memcpy(lhdr, &kv.format, sizeof(kv.format));
        const int64_t dims[6] = {kv.cells, kv.heads, kv.head_dim, kv.page_size, kv.pooled_rows, kv.idx_dim};
        std::memcpy(lhdr + sizeof(kv.format), dims, sizeof(dims));
        w.write(lhdr, sizeof(lhdr));
        const int kv_type = (kv.format & 15) == strata::kernels::kKvF16 ? 2 : 0;
        w.part(kv.k, kv_type); w.part(kv.v, kv_type); w.part(kv.k_scale); w.part(kv.v_scale);
        w.part(kv.pooled, sizeof(float));
    }
    const uint64_t end = dw.bytes_written();
    bool ok = w.ok && end > 0;
    if (ok) {
        const size_t seal_offset = prefix_frame.size() - kFrameTrailerBytes;
        const uint64_t body_hash = w.hash.digest();
        std::memcpy(prefix_frame.data() + seal_offset, &body_hash, sizeof(body_hash));
        Hash hh;
        hh.update(prefix_frame.data() + kFrameHeaderOff,
                  prefix_frame.size() - kFrameHeaderOff - sizeof(uint64_t));
        const uint64_t header_hash = hh.digest();
        std::memcpy(prefix_frame.data() + seal_offset + sizeof(body_hash), &header_hash, sizeof(header_hash));
        ok = dw.finish_and_publish(error, prefix_frame.data() + seal_offset, seal_offset, kFrameTrailerBytes);
    }
    if (!ok) {
        if (error.empty()) error = !w.io_err.empty() ? w.io_err : ("cannot write " + path.string());
        dw.abort();
        return false;
    }
    last_io_direct_.store(dw.used_direct(), std::memory_order_release);
    written = static_cast<size_t>(end);
    if (published_path != nullptr) *published_path = path;
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < entries_.size();) {
        const Entry& e = entries_[i];
        const ConversationCheckpoint* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        if (e.path != path && e.cvec == image.cvec && e.loop_tag == 0 && deepest != nullptr &&
            conversation_keeps_images(e.live, image.live.ids, image.live.imgs) &&
            conversation_chain_holds(*deepest, image.live.ids, image.live.imgs, image.checkpoints)) {
            const fs::path doomed = e.path;
            remove_file_locked(doomed);
            continue;
        }
        ++i;
    }
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == path; }),
                   entries_.end());
    Entry e;
    e.path = std::move(path);
    e.checkpoints.reserve(h.checkpoints.size());
    for (const auto& c : h.checkpoints) e.checkpoints.push_back(prefix_of(h, c));
    e.live.ids = std::move(h.ids);
    e.live.imgs = std::move(h.imgs);
    e.cvec = h.cvec;
    e.loop_tag = h.loop_tag;
    e.payload = payload;
    entries_.push_back(std::move(e));
    expire_locked();
    return true;
}

} // namespace strata::core
