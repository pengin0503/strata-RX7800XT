#pragma once

#include "strata/kernels/ngram.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels {
struct PleKeyReuseHits {
    size_t bigram = 0;
    size_t trigram = 0;
    size_t rows_built = 0;
};

// The PLE table's 8 bigram and 8 trigram IDs each depend on just one
// complete 64-bit mixed value and the constants for this call. Keep the
// families separate: a shared bigram does not prove a shared trigram.
// A collision or a new chunk is always a miss, never a different row.
// Production stops on a sparse 512-row block; the caller then builds the
// remaining rows via ngram_rows with the two actual preceding token IDs.
template<bool StopIfSparse = false>
inline PleKeyReuseHits ple_contiguous_keys_reuse(const int64_t* tokens, size_t count, const int32_t* prev,
                                                 const PleConsts& c, uint32_t* out) {
    static_assert(NGRAM_SIZE == 3 && HEADS_PER_NGRAM == 8 && PLE_N_HEADS == 16);
    if (!tokens || !count || !prev || !out) return {};
    constexpr size_t probe = 512;
    if constexpr (StopIfSparse) if (count < 2 * probe) return {};
    constexpr size_t slots = 256;
    struct Entry { uint64_t mixed; uint32_t rows[HEADS_PER_NGRAM]; };
    struct Family {
        Entry entry[slots];  // Never read until its bit is set.
        std::array<uint64_t, slots / 64> valid{};
    } cache[2];
#if defined(__SIZEOF_INT128__)
    uint64_t inv[PLE_N_HEADS];
    for (int h = 0; h < PLE_N_HEADS; ++h)
        inv[h] = c.vocab[h] ? (~uint64_t{0}) / c.vocab[h] : 0;
#endif
    const auto fill = [&](int family, uint64_t mixed, uint32_t* dst) {
        const size_t slot = (mixed ^ (mixed >> 32)) & (slots - 1);
        auto& f = cache[family];
        auto& entry = f.entry[slot];
        auto& live = f.valid[slot / 64];
        const auto bit = uint64_t{1} << (slot % 64);
        const bool hit = (live & bit) && entry.mixed == mixed;
        if (!hit) {
            entry.mixed = mixed;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = family * HEADS_PER_NGRAM + g;
                const uint64_t d = c.vocab[h];
                uint64_t rem = 0;
                if (d != 0) {
#if defined(__SIZEOF_INT128__)
                    const uint64_t q = uint64_t(((__uint128_t) mixed * inv[h]) >> 64);
                    rem = mixed - q * d;
                    if (rem >= d) rem -= d;
#else
                    rem = mixed % d;
#endif
                }
                entry.rows[g] = uint32_t(rem + c.offset[h]);
            }
            live |= bit;
        }
        std::memcpy(dst, entry.rows, sizeof(entry.rows));
        return hit;
    };
    const auto cut = [](int32_t token) { return token < 0 || token == PLE_EOS_TOKEN_ID; };
    int32_t older = prev[0], newer = prev[1];
    PleKeyReuseHits result;
    [[maybe_unused]] size_t last_hits = 0;
    for (size_t i = 0; i < count; ++i, out += PLE_N_HEADS) {
        const int32_t token = int32_t(tokens[i]);
        const bool reset = cut(newer);
        const auto b = uint64_t(token) * c.mult[0] ^ uint64_t(reset ? PLE_EOS_TOKEN_ID : newer) * c.mult[1];
        const auto t = b ^ uint64_t(reset || cut(older) ? PLE_EOS_TOKEN_ID : older) * c.mult[2];
        result.bigram += fill(0, b, out);
        result.trigram += fill(1, t, out + HEADS_PER_NGRAM);
        older = newer;
        newer = token;
        if constexpr (StopIfSparse) {
            if ((i + 1) % probe == 0 && i + 1 < count) {
                const size_t total_hits = result.bigram + result.trigram;
                if (total_hits - last_hits < (2 * probe * 35 + 99) / 100) {
                    result.rows_built = i + 1;
                    return result;
                }
                last_hits = total_hits;
            }
        }
    }
    result.rows_built = count;
    return result;
}
}  // namespace strata::kernels
