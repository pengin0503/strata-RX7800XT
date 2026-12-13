// src/image/vae/safetensors_lite.hpp - read the tensor table of a .safetensors file (the format: an 8-byte little-endian
// header length, a JSON object {name: {"dtype", "shape", "data_offsets": [begin, end]}, "__metadata__": {...}}, then the
// data).  Only what a model file of ours needs: string keys, the three fields above, numbers and arrays of numbers; the
// "__metadata__" object is skipped.  No third-party JSON code.  Header-only, host-only.
// Zen 5 / Linux NVMe read-only hardening: O_RDONLY | O_CLOEXEC, POSIX_FADV_SEQUENTIAL, MADV_HUGEPAGE,
// EINTR-safe pread (shared single fd in parallel reads), zero-alloc integer parsing, and strictly 0 B SSD writes.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::image {

struct StTensor {
    std::string dtype;               // "BF16", "F16", "F32", ...
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;     // byte offsets from the start of the data section
};

struct StFile {
    std::map<std::string, StTensor> tensors;
    uint64_t data_start = 0;         // file offset of the data section
};

namespace st_detail {

#if !defined(_WIN32)
struct RoFd {
    int fd = -1;
    explicit RoFd(const std::string& path) noexcept {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#if defined(POSIX_FADV_SEQUENTIAL)
        if (fd >= 0) (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    ~RoFd() {
        if (fd >= 0) ::close(fd);
    }
    RoFd(const RoFd&) = delete;
    RoFd& operator=(const RoFd&) = delete;
    bool valid() const noexcept { return fd >= 0; }
};

inline bool pread_exact(int fd, void* dst, size_t len, uint64_t off) noexcept {
    unsigned char* p = static_cast<unsigned char*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n > 0) {
            done += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

inline void advise_hugepage(void* ptr, size_t len) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t kHugeThresh = 2ULL << 20;
    if (ptr == nullptr || len < kHugeThresh) return;
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(ptr) + 4095u) & ~uintptr_t{4095u};
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ptr) + len) & ~uintptr_t{4095u};
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0), MADV_HUGEPAGE);
    }
#else
    (void) ptr;
    (void) len;
#endif
}
#endif

struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    explicit Parser(const std::string& t) : s(t) {}
    void ws() noexcept { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool eat(char c) noexcept { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    bool str(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return fail("string expected");
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') {
                if (i + 1 >= s.size()) return fail("bad escape");
                char e = s[i + 1];
                if (e == 'u') {                          // names are ASCII; keep \uXXXX as-is (never matched)
                    out.append(s, i, 6);
                    i += 6;
                    continue;
                }
                out += (e == 'n') ? '\n' : (e == 't') ? '\t' : e;
                i += 2;
                continue;
            }
            out += s[i++];
        }
        if (i >= s.size()) return fail("unterminated string");
        ++i;
        return true;
    }
    bool num(int64_t& v) {
        ws();
        size_t j = i;
        bool neg = false;
        if (j < s.size() && s[j] == '-') {
            neg = true;
            ++j;
        }
        const size_t digits_start = j;
        uint64_t acc = 0;
        constexpr uint64_t kMaxPos = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        const uint64_t limit = neg ? (kMaxPos + 1ULL) : kMaxPos;
        while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s[j] - '0');
            if (acc > (limit - d) / 10ULL) return fail("number overflow");
            acc = acc * 10ULL + d;
            ++j;
        }
        if (j == digits_start) return fail("number expected");
        v = neg ? (acc == kMaxPos + 1ULL ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(acc))
                : static_cast<int64_t>(acc);
        i = j;
        return true;
    }
    bool skip_value() {               // any JSON value (for __metadata__ and unknown fields)
        ws();
        if (i >= s.size()) return fail("value expected");
        char c = s[i];
        if (c == '"') { std::string t; return str(t); }
        if (c == '{' || c == '[') {
            char close = c == '{' ? '}' : ']';
            ++i;
            if (eat(close)) return true;
            do {
                if (c == '{') { std::string k; if (!str(k) || !eat(':')) return fail("object"); }
                if (!skip_value()) return false;
            } while (eat(','));
            return eat(close) || fail("unterminated container");
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;   // number, true, false, null
        return true;
    }
    bool int_array(std::vector<int64_t>& out) {
        out.clear();
        if (!eat('[')) return fail("[ expected");
        if (eat(']')) return true;
        do { int64_t v; if (!num(v)) return false; out.push_back(v); } while (eat(','));
        return eat(']') || fail("] expected");
    }
    bool fail(const char* m) { if (err.empty()) err = std::string(m) + " at byte " + std::to_string(i); return false; }
};
}  // namespace st_detail

// Parse the header of `path` into `out`.  Returns an empty string on success, else the reason.
inline std::string st_read_header(const std::string& path, StFile& out) {
    unsigned char len8[8];
    uint64_t n = 0;
    std::string text;
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    if (!st_detail::pread_exact(ro.fd, len8, 8, 0)) return "short file " + path;
    for (int k = 7; k >= 0; --k) n = (n << 8) | len8[k];
    if (n == 0 || n > (64u << 20)) return "implausible header length in " + path;
    text.resize(static_cast<size_t>(n));
    if (!st_detail::pread_exact(ro.fd, &text[0], static_cast<size_t>(n), 8)) return "short header in " + path;
#else
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    if (std::fread(len8, 1, 8, f) != 8) { std::fclose(f); return "short file " + path; }
    for (int k = 7; k >= 0; --k) n = (n << 8) | len8[k];
    if (n == 0 || n > (64u << 20)) { std::fclose(f); return "implausible header length in " + path; }
    text.resize(static_cast<size_t>(n));
    if (std::fread(&text[0], 1, static_cast<size_t>(n), f) != n) { std::fclose(f); return "short header in " + path; }
    std::fclose(f);
#endif
    out = StFile{};
    out.data_start = 8 + n;
    st_detail::Parser p(text);
    if (!p.eat('{')) return "header is not a JSON object";
    if (p.eat('}')) return "";
    std::string name;
    std::string key;
    std::vector<int64_t> offsets;
    offsets.reserve(2);
    do {
        if (!p.str(name) || !p.eat(':')) return "header: " + p.err;
        if (name == "__metadata__") { if (!p.skip_value()) return "header: " + p.err; continue; }
        StTensor t;
        if (!p.eat('{')) return "header: tensor entry is not an object";
        if (!p.eat('}')) {
            do {
                if (!p.str(key) || !p.eat(':')) return "header: " + p.err;
                if (key == "dtype") { if (!p.str(t.dtype)) return "header: " + p.err; }
                else if (key == "shape") { if (!p.int_array(t.shape)) return "header: " + p.err; }
                else if (key == "data_offsets") {
                    if (!p.int_array(offsets) || offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0])
                        return "header: bad data_offsets";
                    t.begin = (uint64_t) offsets[0];
                    t.end = (uint64_t) offsets[1];
                } else if (!p.skip_value()) return "header: " + p.err;
            } while (p.eat(','));
            if (!p.eat('}')) return "header: } expected";
        }
        out.tensors[name] = std::move(t);
    } while (p.eat(','));
    if (!p.eat('}')) return "header: } expected at the end";
    return "";
}

// Read the whole data section (one sequential read; the decoder converts from memory).
inline std::string st_read_all(const std::string& path, const StFile& file, std::vector<unsigned char>& bytes) {
    uint64_t end = 0;
    for (const auto& kv : file.tensors) end = kv.second.end > end ? kv.second.end : end;
    bytes.resize(static_cast<size_t>(end));
    if (bytes.empty()) return "";
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    st_detail::advise_hugepage(bytes.data(), bytes.size());
    return st_detail::pread_exact(ro.fd, bytes.data(), bytes.size(), file.data_start) ? "" : "short read in " + path;
#else
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    int rc = _fseeki64(f, (long long) file.data_start, SEEK_SET);
    size_t got = rc == 0 ? std::fread(bytes.data(), 1, bytes.size(), f) : 0;
    std::fclose(f);
    return got == bytes.size() ? "" : "short read in " + path;
#endif
}

// The same into a buffer that is not zero-filled first, read in `threads` parts at once.
// On POSIX/Linux, all worker threads share one strictly read-only O_RDONLY|O_CLOEXEC fd via EINTR-safe pread.
inline std::string st_read_all_parallel(const std::string& path, const StFile& file, std::unique_ptr<unsigned char[]>& buf,
                                        size_t& size, int threads) {
    uint64_t end = 0;
    for (const auto& kv : file.tensors) end = kv.second.end > end ? kv.second.end : end;
    size = (size_t) end;
    buf.reset(new unsigned char[size ? size : 1]);
    if (size == 0) return "";
    const int parts = threads < 1 ? 1 : (threads > 16 ? 16 : threads);
    const size_t step = (size + (size_t) parts - 1) / (size_t) parts;
    std::vector<std::string> errs((size_t) parts);
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    st_detail::advise_hugepage(buf.get(), size);
    if (parts == 1) {
        return st_detail::pread_exact(ro.fd, buf.get(), size, file.data_start) ? "" : "short read in " + path;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t) parts);
    for (int p = 0; p < parts; ++p) {
        pool.emplace_back([&, p]() {
            const size_t b = (size_t) p * step, e = b + step < size ? b + step : size;
            if (b >= e) return;
            if (!st_detail::pread_exact(ro.fd, buf.get() + b, e - b, file.data_start + b)) {
                errs[(size_t) p] = "short read in " + path;
            }
        });
    }
    for (auto& t : pool) t.join();
#else
    std::vector<std::thread> pool;
    pool.reserve((size_t) parts);
    for (int p = 0; p < parts; ++p) {
        pool.emplace_back([&, p]() {
            const size_t b = (size_t) p * step, e = b + step < size ? b + step : size;
            if (b >= e) return;
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { errs[(size_t) p] = "cannot open " + path; return; }
            int rc = _fseeki64(f, (long long) (file.data_start + b), SEEK_SET);
            size_t got = rc == 0 ? std::fread(buf.get() + b, 1, e - b, f) : 0;
            std::fclose(f);
            if (got != e - b) errs[(size_t) p] = "short read in " + path;
        });
    }
    for (auto& t : pool) t.join();
#endif
    for (const auto& e : errs)
        if (!e.empty()) return e;
    return "";
}

// Read the raw bytes of one tensor.
inline std::string st_read_tensor(const std::string& path, const StFile& file, const StTensor& t,
                                  std::vector<unsigned char>& bytes) {
    bytes.resize(static_cast<size_t>(t.end - t.begin));
    if (bytes.empty()) return "";
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    st_detail::advise_hugepage(bytes.data(), bytes.size());
    return st_detail::pread_exact(ro.fd, bytes.data(), bytes.size(), file.data_start + t.begin)
               ? ""
               : "short read in " + path;
#else
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    int rc = _fseeki64(f, (long long) (file.data_start + t.begin), SEEK_SET);
    size_t got = rc == 0 ? std::fread(bytes.data(), 1, bytes.size(), f) : 0;
    std::fclose(f);
    return got == bytes.size() ? "" : "short read in " + path;
#endif
}

}  // namespace strata::image
