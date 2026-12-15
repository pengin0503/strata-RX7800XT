// Bounded host staging for the drafter's dense runtime pack.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::core::mtp_dense_io {
inline constexpr size_t kWindowBytes = 16u << 20;

template<class Tensor>
bool validate(const std::vector<Tensor>& tensors, uint64_t file_bytes, std::string& err) {
    if (file_bytes == 0 || file_bytes > SIZE_MAX || tensors.empty()) {
        err = "mtp: empty or unaddressable dense.bin/index";
        return false;
    }
    std::vector<const Tensor*> ordered;
    ordered.reserve(tensors.size());
    std::unordered_set<std::string> names;
    names.reserve(tensors.size());
    for (const auto& t : tensors) {
        if (t.off > file_bytes || t.bytes > file_bytes - t.off) {
            err = "mtp: " + t.name + " lies outside dense.bin";
            return false;
        }
        if (!names.insert(t.name).second) {
            err = "mtp: duplicate dense.txt tensor " + t.name;
            return false;
        }
        const uint64_t stride = t.kind == "q8_0" ? 34 : t.kind == "f32" ? 4 : t.kind == "bf16" ? 2 : 0;
        const uint64_t mul = t.kind == "q8_0" ? 32 : 1;
        const uint64_t align = stride == 4 ? 4 : 2;
        const int64_t rows = t.rows, cols = t.cols;
        if (!stride || rows < 1 || cols < 1 || t.off % align || cols % mul ||
            (uint64_t) cols / mul > UINT64_MAX / stride) {
            err = "mtp: invalid dense.txt geometry for " + t.name;
            return false;
        }
        const uint64_t row_bytes = (uint64_t) cols / mul * stride;
        if ((uint64_t) rows > UINT64_MAX / row_bytes || (uint64_t) rows * row_bytes != t.bytes) {
            err = "mtp: dense.txt size does not match shape for " + t.name;
            return false;
        }
        ordered.push_back(&t);
    }
    std::sort(ordered.begin(), ordered.end(), [](const Tensor* a, const Tensor* b) { return a->off < b->off; });
    for (size_t i = 1; i < ordered.size(); ++i) {
        const auto& left = *ordered[i-1];
        const auto& right = *ordered[i];
        if (right.off - left.off < left.bytes) {
            err = "mtp: dense.txt tensors overlap (" + left.name + ", " + right.name + ")";
            return false;
        }
    }
    return true;
}

/// upload must finish reading src before it returns, even on a failure.
/// "kept" is the whole caller-owned source for the Q4 conversion, otherwise one
/// bounded pageable window is reused. Neither form allocates pinned memory.
template<class Upload>
bool read_chunks(FILE* in, size_t bytes, void* kept, Upload&& upload, std::string& err,
                 size_t window_bytes = kWindowBytes) {
    if (!in || !bytes || !window_bytes) {
        err = "mtp: invalid dense.bin read";
        return false;
    }
    const size_t cap = kept ? bytes : std::min(bytes, window_bytes);
    std::unique_ptr<uint8_t[]> stage(kept ? nullptr : new uint8_t[cap]);  // fread overwrites every uploaded byte
    auto* buf = kept ? static_cast<uint8_t*>(kept) : stage.get();
    for (size_t off = 0; off < bytes;) {
        const size_t n = std::min(cap, bytes - off);
        size_t got = 0;
        while (got < n) {
            errno = 0;
            got += std::fread(buf + got, 1, n - got, in);
            if (got == n) break;
            if (std::ferror(in) && errno == EINTR) { std::clearerr(in); continue; }
            err = "mtp: dense.bin is truncated or unreadable";
            return false;
        }
        if (!upload(buf, off, n)) {
            err = "mtp: dense weights upload failed";
            return false;
        }
        off += n;
    }
    return true;
}
}  // namespace strata::core::mtp_dense_io
