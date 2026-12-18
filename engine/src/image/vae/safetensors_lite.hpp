// src/image/vae/safetensors_lite.hpp - read the tensor table of a .safetensors file (the format: an 8-byte little-endian
// header length, a JSON object {name: {"dtype", "shape", "data_offsets": [begin, end]}, "__metadata__": {...}}, then the
// data).  Only what a model file of ours needs: string keys, the three fields above, numbers and arrays of numbers; the
// "__metadata__" object is skipped.  No third-party JSON code.  Header-only, host-only.
// Zen 5 / Linux NVMe read-only hardening: O_RDONLY | O_CLOEXEC, POSIX_FADV_SEQUENTIAL, MADV_HUGEPAGE,
// EINTR-safe pread (shared single fd in parallel reads), zero-alloc integer parsing, and strictly 0 B SSD writes.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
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

inline bool covers(int fd, uint64_t begin, uint64_t count) noexcept {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) return false;
    const auto size = static_cast<uint64_t>(st.st_size);
    return begin <= size && count <= size - begin;
}

inline bool pread_exact(int fd, void* dst, size_t len, uint64_t off) noexcept {
    constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (off > kMaxOff || len > kMaxOff - off) return false;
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

// Joining belongs to the scope, including when a later worker cannot
// start. Empty pieces are never submitted, and the workers only report a
// byte flag, so error reporting needs no allocation in their threads.
template<class Read>
bool read_parts(size_t size, int threads, const Read& read) {
    if (!size) return true;
    const size_t parts = std::min(size, size_t(std::max(1, std::min(threads, 16))));
    if (parts == 1) return read(0, size);
    const size_t step = 1 + (size - 1) / parts;
    std::vector<unsigned char> ok(parts, 1);
    std::vector<std::thread> pool;
    pool.reserve(parts);
    struct Join {
        std::vector<std::thread>& threads;
        ~Join() { for (auto& t : threads) if (t.joinable()) t.join(); }
    };
    {
        const Join join{pool};
        try {
            for (size_t p = 0, b = 0; b < size; ++p) {
                const size_t len = std::min(step, size - b);
                pool.emplace_back([&, p, b, len] { ok[p] = read(b, len); });
                b += len;
            }
        } catch (const std::system_error&) {
            return false;
        }
    }
    return std::all_of(ok.begin(), ok.end(), [](unsigned char v) { return v != 0; });
}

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
                    if (i + 6 > s.size()) return fail("truncated unicode escape");
                    for (size_t k = 2; k < 6; ++k) {
                        if (!std::isxdigit(static_cast<unsigned char>(s[i + k]))) return fail("bad unicode escape");
                    }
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
    bool skip_value(int depth = 0) {  // any JSON value (for __metadata__ and unknown fields)
        constexpr int kMaxSkipDepth = 64;
        if (depth > kMaxSkipDepth) return fail("json nesting too deep");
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
                if (!skip_value(depth + 1)) return false;
            } while (eat(','));
            return eat(close) || fail("unterminated container");
        }
        const size_t start = i;
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;   // number, true, false, null
        if (i == start) return fail("value expected");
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
    if (!st_detail::covers(ro.fd, 8, n)) return "short header in " + path;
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
    StFile parsed;
    parsed.data_start = 8 + n;
    st_detail::Parser p(text);
    if (!p.eat('{')) return "header is not a JSON object";
    const bool empty = p.eat('}');
    std::string name;
    std::string key;
    std::vector<int64_t> offsets;
    offsets.reserve(2);
    if (!empty) do {
        if (!p.str(name)) return "header: " + p.err;
        if (!p.eat(':')) return "header: : expected after tensor name";
        if (name == "__metadata__") { if (!p.skip_value()) return "header: " + p.err; continue; }
        StTensor t;
        bool dtype = false, shape = false, extent = false;
        if (!p.eat('{')) return "header: tensor entry is not an object";
        if (!p.eat('}')) {
            do {
                if (!p.str(key)) return "header: " + p.err;
                if (!p.eat(':')) return "header: : expected after tensor field";
                if (key == "dtype") {
                    if (dtype || !p.str(t.dtype) || t.dtype.empty()) return "header: invalid dtype";
                    dtype = true;
                } else if (key == "shape") {
                    if (shape || !p.int_array(t.shape) ||
                        std::any_of(t.shape.begin(), t.shape.end(), [](int64_t v) { return v < 0; }))
                        return "header: invalid shape";
                    shape = true;
                } else if (key == "data_offsets") {
                    if (extent || !p.int_array(offsets) || offsets.size() != 2 ||
                        offsets[0] < 0 || offsets[1] < offsets[0])
                        return "header: bad data_offsets";
                    t.begin = static_cast<uint64_t>(offsets[0]);
                    t.end = static_cast<uint64_t>(offsets[1]);
                    extent = true;
                } else if (!p.skip_value()) return "header: " + p.err;
            } while (p.eat(','));
            if (!p.eat('}')) return "header: } expected";
        }
        if (!dtype || !shape || !extent) return "header: incomplete tensor entry";
        if (!parsed.tensors.emplace(name, std::move(t)).second) return "header: duplicate tensor name";
    } while (p.eat(','));
    if (!empty && !p.eat('}')) return "header: } expected at the end";
    p.ws();
    if (p.i != text.size()) return "header: extra content after JSON object";
    out = std::move(parsed);
    return "";
}

// Read the whole data section (one sequential read; the decoder converts from memory).
inline std::string st_read_all(const std::string& path, const StFile& file, std::vector<unsigned char>& bytes) {
    uint64_t end = 0;
    for (const auto& kv : file.tensors) end = kv.second.end > end ? kv.second.end : end;
    if (end > bytes.max_size()) return "data section is too large";
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    if (!st_detail::covers(ro.fd, file.data_start, end)) return "short read in " + path;
    bytes.resize(static_cast<size_t>(end));
    st_detail::advise_hugepage(bytes.data(), bytes.size());
    return st_detail::pread_exact(ro.fd, bytes.data(), bytes.size(), file.data_start) ? "" : "short read in " + path;
#else
    bytes.resize(static_cast<size_t>(end));
    if (bytes.empty()) return "";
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
    if (!buf) size = 0; // a size without an owned buffer is not a valid snapshot
    uint64_t end = 0;
    for (const auto& kv : file.tensors) end = kv.second.end > end ? kv.second.end : end;
    if (end > std::numeric_limits<size_t>::max()) return "data section is too large";
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    if (!st_detail::covers(ro.fd, file.data_start, end)) return "short read in " + path;
#endif
    const size_t new_size = static_cast<size_t>(end);
    // Publish the new data only after all parts succeed. Do not clobber a
    // caller's previous snapshot when opening or reading a replacement fails.
    std::unique_ptr<unsigned char[]> pending(new (std::nothrow) unsigned char[new_size ? new_size : 1]);
    if (!pending) return "out of memory reading " + path;
#if !defined(_WIN32)
    st_detail::advise_hugepage(pending.get(), new_size);
    const auto read = [&](size_t begin, size_t count) noexcept {
        return st_detail::pread_exact(ro.fd, pending.get() + begin, count, file.data_start + begin);
    };
#else
    const auto read = [&](size_t begin, size_t count) noexcept {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        const int rc = _fseeki64(f, static_cast<long long>(file.data_start + begin), SEEK_SET);
        const size_t got = rc == 0 ? std::fread(pending.get() + begin, 1, count, f) : 0;
        std::fclose(f);
        return got == count;
    };
#endif
    if (!st_detail::read_parts(new_size, threads, read)) {
        return "could not complete parallel read in " + path;
    }
    buf = std::move(pending);
    size = new_size;
    return "";
}

// Read the raw bytes of one tensor.
inline std::string st_read_tensor(const std::string& path, const StFile& file, const StTensor& t,
                                  std::vector<unsigned char>& bytes) {
    if (t.end < t.begin || t.end - t.begin > bytes.max_size()) return "invalid tensor extent";
#if !defined(_WIN32)
    st_detail::RoFd ro(path);
    if (!ro.valid()) return "cannot open " + path;
    if (!st_detail::covers(ro.fd, file.data_start, t.end)) return "short read in " + path;
    bytes.resize(static_cast<size_t>(t.end - t.begin));
    st_detail::advise_hugepage(bytes.data(), bytes.size());
    return st_detail::pread_exact(ro.fd, bytes.data(), bytes.size(), file.data_start + t.begin)
               ? ""
               : "short read in " + path;
#else
    bytes.resize(static_cast<size_t>(t.end - t.begin));
    if (bytes.empty()) return "";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    int rc = _fseeki64(f, (long long) (file.data_start + t.begin), SEEK_SET);
    size_t got = rc == 0 ? std::fread(bytes.data(), 1, bytes.size(), f) : 0;
    std::fclose(f);
    return got == bytes.size() ? "" : "short read in " + path;
#endif
}

}  // namespace strata::image
