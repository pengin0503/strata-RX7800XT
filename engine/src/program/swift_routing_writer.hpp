#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::program {

// Native little-endian routing trace: layer, k, k IDs, then k FP32 weights.
// The verifier reports no weights; its rows historically contained zero bits.
struct RoutingWriter {
    std::FILE* file = nullptr;
    uint64_t records = 0;
    bool failed = false;

    void write(int64_t layer, int64_t rows, int64_t k, const int32_t* ids, const float* weights,
               int64_t layers) {
        if (!file || failed) return;
        constexpr int64_t max_k = 64, batch = 8;
        static_assert(sizeof(int32_t) == sizeof(float));
        if (layer < 0 || layer >= layers || layer > INT32_MAX || rows < 0 ||
            k < 1 || k > max_k || !ids || (weights && rows != 1)) {
            failed = true;
            return;
        }
        const size_t width = size_t(2 + 2 * k);
        const size_t size = size_t(k) * sizeof(int32_t);
        std::array<int32_t, batch * (2 + 2 * max_k)> block;
        while (rows > 0) {
            const int64_t n = (std::min)(rows, batch);
            for (int64_t i = 0; i < n; ++i) {
                int32_t* row = block.data() + size_t(i) * width;
                row[0] = int32_t(layer);
                row[1] = int32_t(k);
                std::memcpy(row + 2, ids, size);
                if (weights) std::memcpy(row + 2 + k, weights, size);
                else std::memset(row + 2 + k, 0, size);
                ids += k;
            }
            const size_t wrote = std::fwrite(block.data(), width * sizeof(int32_t), size_t(n), file);
            records += wrote;
            if (wrote != size_t(n)) {
                failed = true;
                return;
            }
            rows -= n;
        }
    }

    bool flush() {
        if (file && !failed && (std::fflush(file) != 0 || std::ferror(file))) failed = true;
        return !failed;
    }
};

}  // namespace strata::program
