// Swift T4-8: optional, offline, single-sequence draft-output calibration.
// Host-only, little endian. See terminal/tools/mtp_distill.py for the paired reader.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::core::mtp_distill {

inline const char* setting(const char* key) {
    if (!key || !*key) return nullptr;
    const char* v = std::getenv(key);
    return v && *v ? v : nullptr;
}
inline const char* capture_path() {
    static const auto path = setting("STRATA_MTP_DISTILL_CAPTURE");
    return path;
}
inline const char* head_path() {
    static const auto path = setting("STRATA_MTP_DISTILL_HEAD");
    return path;
}

// CRC32/IEEE matches Python zlib.crc32. Detect stale base bytes, a different
// subset order, truncated/trailing data and accidental damage; not authentication.
inline uint32_t crc(const void* data, size_t bytes, uint32_t previous = 0) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < t.size(); ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c >> 1) ^ ((c & 1) ? 0xedb88320u : 0u);
            t[i] = c;
        }
        return t;
    }();
    if (!data || bytes == 0) return previous;
    auto p = static_cast<const uint8_t*>(data);
    uint32_t c = ~previous;
    for (size_t i = 0; i < bytes; ++i) c = (c >> 8) ^ table[(c ^ p[i]) & 255];
    return ~c;
}

using Header = std::array<uint32_t, 5>; // width, rows, full vocab, base+IDs CRC, payload CRC
inline Header header(int width, int vocab, const std::vector<int32_t>& ids, const std::vector<uint8_t>& q4) {
    return {uint32_t(width), uint32_t(ids.size()), uint32_t(vocab),
            crc(q4.data(), q4.size(), crc(ids.data(), ids.size() * sizeof(int32_t))), 0};
}

inline bool load(const char* path, const Header& expected, std::vector<uint8_t>& q4, std::string& err,
                 size_t* modified = nullptr) {
    if (!path || !*path) {
        err = "mtp distill: missing sidecar path";
        return false;
    }
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path, "rb"), &std::fclose);
    char magic[8];
    Header h;
    if (q4.empty() || q4.size() % 18 || !f || std::fread(magic, 1, 8, f.get()) != 8 || std::memcmp(magic, "SMTPOUT1", 8) ||
        std::fread(h.data(), 4, 5, f.get()) != 5 || !std::equal(h.begin(), h.begin() + 4, expected.begin())) {
        err = "mtp distill: missing sidecar or incompatible geometry, vocabulary order or base Q4_0 weights";
        return false;
    }
    // SMTPOUT1 can change only the two scale bytes of each 18-byte
    // block. Stage just those bytes and stream the rest through CRC and
    // code validation. Never mutate the base or report a count on failure.
    std::vector<uint16_t> scales(q4.size() / 18);
    std::array<uint8_t, 1024 * 18> chunk;
    uint32_t checksum = 0;
    for (size_t first = 0; first < q4.size();) {
        const size_t bytes = (std::min)(chunk.size(), q4.size() - first);
        if (std::fread(chunk.data(), 1, bytes, f.get()) != bytes) {
            err = "mtp distill: invalid sidecar size or CRC";
            return false;
        }
        checksum = crc(chunk.data(), bytes, checksum);
        for (size_t j = 0; j < bytes; j += 18) {
            const auto* block = chunk.data() + j;
            if ((block[1] & 0x7c) == 0x7c || std::memcmp(block + 2, q4.data() + first + j + 2, 16)) {
                err = "mtp distill: invalid scale or altered 4-bit codes";
                return false;
            }
            std::memcpy(&scales[(first + j) / 18], block, 2);
        }
        first += bytes;
    }
    if (std::fgetc(f.get()) != EOF || std::ferror(f.get()) || checksum != h[4]) {
        err = "mtp distill: invalid sidecar size or CRC";
        return false;
    }
    size_t count = 0;
    for (size_t i = 0; i < scales.size(); ++i) {
        auto* scale = q4.data() + i * 18;
        if (std::memcmp(scale, &scales[i], 2) == 0) continue;
        std::memcpy(scale, &scales[i], 2);
        ++count;
    }
    if (modified) *modified = count;
    return true;
}

struct Capture {
    std::unique_ptr<FILE, int (*)(FILE*)> file{nullptr, &std::fclose};
    std::vector<int32_t> ids;
    std::vector<uint8_t> xq;
    std::vector<float> target, subset;
    int64_t position = -1;
    int32_t anchor = -1;
    int written = 0;
    bool pending() const { return position >= 0; }
    bool write(const void* src, size_t bytes) {
        return file && std::fwrite(src, 1, bytes, file.get()) == bytes;
    }
    bool open(const char* path, const Header& h, const std::vector<int32_t>& tokens,
              const std::vector<uint8_t>& base, std::string& err) {
        if (file) { err = "mtp distill: capture requires a single drafter"; return false; }
        if (!path || !*path) { err = "mtp distill: missing capture path"; return false; }
        if (!h[0] || h[0] % 32 || h[1] < 2 || h[1] != tokens.size() || h[1] > h[2] ||
            uint64_t(h[0] / 32) * 18 * h[1] != base.size() ||
            std::any_of(tokens.begin(), tokens.end(), [&](int32_t id) { return id < 0 || uint32_t(id) >= h[2]; })) {
            err = "mtp distill: invalid draft shape or token IDs";
            return false;
        }
        std::vector<int32_t> next_ids = tokens;
        std::vector<uint8_t> next_xq(static_cast<size_t>(h[0] / 32u) * 36u);
        std::vector<float> next_target(h[2]);
        std::vector<float> next_subset(next_ids.size());
        std::unique_ptr<FILE, int (*)(FILE*)> tmp(std::fopen(path, "wbx"), &std::fclose);
        auto write_tmp = [&](const void* src, size_t n) {
            return tmp && std::fwrite(src, 1, n, tmp.get()) == n;
        };
        if (!tmp || !write_tmp("SMTPCAP1", 8) || !write_tmp(h.data(), 20) ||
            !write_tmp(tokens.data(), tokens.size() * 4) || !write_tmp(base.data(), base.size()) ||
            std::fflush(tmp.get())) {
            err = "mtp distill: cannot create a fresh capture file";
            return false;
        }
        ids = std::move(next_ids);
        xq = std::move(next_xq);
        target = std::move(next_target);
        subset = std::move(next_subset);
        file = std::move(tmp);
        return true;
    }
    bool commit(int64_t pos, int32_t token, std::string& err) {
        if (!file || !pending() || pos != position || token != anchor) {
            err = "mtp distill: verifier position/anchor does not match the pending draft";
            return false;
        }
        if (subset.size() < ids.size() || target.empty()) {
            err = "mtp distill: capture buffers not initialized";
            return false;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= target.size()) {
                err = "mtp distill: token ID out of teacher vocab bounds";
                return false;
            }
            subset[i] = target[static_cast<size_t>(ids[i])];
            if (!std::isfinite(subset[i])) { err = "mtp distill: nonfinite teacher"; return false; }
        }
        if (!write(&position, 8) || !write(&anchor, 4) || !write(xq.data(), xq.size()) ||
            !write(subset.data(), 4 * subset.size()) || std::fflush(file.get())) {
            err = "mtp distill: capture write failed";
            return false;
        }
        position = -1;
        ++written;
        return true;
    }
};

// The generator's serial draft() and Verifier::run() share a host thread.
// Do not allocate, query a GPU, or write anything for ordinary inference.
inline Capture& capture() { static thread_local Capture c; return c; }

}  // namespace strata::core::mtp_distill
