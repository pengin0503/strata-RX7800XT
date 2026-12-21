// src/q4lite/q4_ple.cpp - see include/strata/q4lite/q4_ple.hpp
#include "strata/q4lite/q4_ple.hpp"
#include "../kernels/cpu/ple_avx2_wired_bridge.hpp"

#include <algorithm>
#include <cstring>

namespace strata::q4lite {

namespace {
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull, kM1 = 0xBF58476D1CE4E5B9ull, kM2 = 0x94D049BB133111EBull;
constexpr uint64_t kPrime1 = 10007;

uint64_t splitmix64(uint64_t v) {
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}
bool is_prime(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}
uint64_t nth_prime_after(uint64_t start, int count) {
    uint64_t p = start;
    for (int i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p)) ++p;
    }
    return p;
}
}  // namespace

void PleHash::init(int ngram_size, int heads_per_ngram, int64_t vocab_base, int unigram_vocab, int seed, int ple_layer_index, int eos_id) {
    if (ngram_size < 2 || ngram_size > 8 || heads_per_ngram <= 0) {
        ngram = 0; heads_per = 0; n_heads = 0; eos = eos_id;
        mult.clear(); vocab.clear(); offset.clear(); total_rows = 0;
        return;
    }
    if (vocab_base < 1) vocab_base = 1;
    ngram = ngram_size;
    heads_per = heads_per_ngram;
    n_heads = (ngram_size - 1) * heads_per_ngram;
    eos = eos_id;
    const uint64_t max_long = (1ull << 63) - 1;
    const uint64_t multiplier_max = max_long / static_cast<uint64_t>(std::max(unigram_vocab, 1));
    const uint64_t half_bound = std::max<uint64_t>(1, multiplier_max / 2);
    const uint64_t base_seed = static_cast<uint64_t>(seed) + kPrime1 * static_cast<uint64_t>(ple_layer_index);
    mult.clear();
    for (int i = 0; i < ngram; ++i) {
        const uint64_t value = base_seed + kGamma * static_cast<uint64_t>(i + 1);
        mult.push_back(2 * (splitmix64(value) % half_bound) + 1);
    }
    vocab.clear();
    offset.clear();
    total_rows = 0;
    // Adjacent heads need successive primes, not independent rescans of
    // the entire prefix. Preserve the old non-positive ordinal behavior.
    uint64_t sz = static_cast<uint64_t>(vocab_base) - 1;
    for (int h = 0; h < n_heads; ++h) {
        const int ordinal = ple_layer_index * n_heads + h + 1;
        if (ordinal > 0) sz = nth_prime_after(sz, h ? 1 : ordinal);
        vocab.push_back(sz);
        offset.push_back(total_rows);
        total_rows += sz;
    }
}

void PleHash::rows(const int32_t* tok, int n, const int32_t* ctx, uint32_t* out) const {
    if (n <= 0 || !tok || !ctx || !out || ngram < 2 || ngram > 8 || heads_per <= 0 || n_heads != (ngram - 1) * heads_per) return;
    if (mult.size() < static_cast<size_t>(ngram) || vocab.size() < static_cast<size_t>(n_heads) || offset.size() < static_cast<size_t>(n_heads)) return;
    // Q4-lite and MIX use this geometry on the token, spec and prompt
    // paths. Preserve the snapshot path for overlapping inputs and output.
    const auto src = reinterpret_cast<uintptr_t>(tok), dst = reinterpret_cast<uintptr_t>(out);
    if (ngram == 3 && heads_per == 8 && n_heads == 16 &&
        (src <= dst ? dst - src >= uint64_t(n) * sizeof(*tok)
                    : src - dst >= uint64_t(n) * 16 * sizeof(*out))) {
#if defined(__SIZEOF_INT128__)
        // Same exact reciprocal as the native PLE path. MIX may replace
        // these vectors directly without init(), so compare all 16 values.
        static thread_local uint64_t keys[16] = {}, inv[16] = {};
        if (std::memcmp(keys, vocab.data(), sizeof(keys)) != 0) {
            for (int h = 0; h < 16; ++h) {
                keys[h] = vocab[h];
                inv[h] = keys[h] ? UINT64_MAX / keys[h] : 0;
            }
        }
#endif
        int32_t older = ctx[0], recent = ctx[1];
        for (int i = 0; i < n; ++i) {
            const int32_t token = tok[i];
            // Only EOS cuts history in this format. Negative tokens are
            // hashed as-is; do not apply the native path's sentinel rule.
            const uint64_t bi = uint64_t(token) * mult[0] ^ uint64_t(recent) * mult[1];
            const uint64_t tri = bi ^ uint64_t(recent == eos ? eos : older) * mult[2];
            auto group = [&](int base, uint64_t mixed) {
                for (int h = base; h < base + 8; ++h) {
                    const uint64_t d = vocab[h];
#if defined(__SIZEOF_INT128__)
                    const uint64_t q = uint64_t((__uint128_t(mixed) * inv[h]) >> 64);
                    uint64_t r = mixed - q * d;
                    if (r >= d) r -= d;
                    if (!d) r = 0;
#else
                    const uint64_t r = d ? mixed % d : 0;
#endif
                    out[h] = uint32_t(r + offset[h]);
                }
            };
            group(0, bi);
            group(8, tri);
            out += 16;
            older = recent;
            recent = token;
        }
        return;
    }
    const int c = ngram - 1;
    const size_t total = static_cast<size_t>(c) + static_cast<size_t>(n);
    int32_t stack_hist[64];
    std::vector<int32_t> heap_hist;
    int32_t* hist = stack_hist;
    if (total > 64) {
        heap_hist.resize(total);
        hist = heap_hist.data();
    }
    for (int i = 0; i < c; ++i) hist[i] = ctx[i];
    for (int i = 0; i < n; ++i) hist[c + i] = tok[i];
    for (int i = 0; i < n; ++i) {
        const int p = c + i;
        int64_t sh[8];   // shifted tokens 0..ngram-1
        sh[0] = hist[p];
        bool ok = true;
        for (int s = 1; s < ngram; ++s) {
            if (ok && (p - s < 0 || hist[p - s] == eos)) ok = false;
            sh[s] = ok ? hist[p - s] : eos;
        }
        uint64_t mixed = static_cast<uint64_t>(sh[0]) * mult[0];
        for (int g = 2; g <= ngram; ++g) {
            mixed ^= static_cast<uint64_t>(sh[g - 1]) * mult[g - 1];
            for (int hh = 0; hh < heads_per; ++hh) {
                const int head = (g - 2) * heads_per + hh;
                const uint64_t v = vocab[head];
                out[static_cast<size_t>(i) * n_heads + head] = v > 0 ? static_cast<uint32_t>(mixed % v + offset[head]) : static_cast<uint32_t>(offset[head]);
            }
        }
    }
}

// Runtime-dispatched PLE gather/dequant entrypoints wired to ple_avx2_wired_bridge.hpp.
// Uses AVX2+FMA software-prefetched kernels when compiled with __AVX2__ && __FMA__
// (and STRATA_PLE_AVX2_GATHER != "0"), otherwise exact scalar fallback.
bool ple_avx2_gather_enabled() noexcept {
    namespace pb = strata::kernels::cpu::ple_bridge;
    return pb::kHaveAvx2Fma && pb::ple_avx2_gather_enabled();
}

const char* ple_avx2_gather_backend_name() noexcept {
    namespace pb = strata::kernels::cpu::ple_bridge;
    return ple_avx2_gather_enabled() ? pb::kActiveBackendName : "scalar-fallback";
}

void ple_gather_dequant_q4_0(const uint8_t* embd_table,
                             size_t row_bytes,
                             const int32_t* token_ids,
                             size_t num_tokens,
                             size_t dim,
                             const float* row_scales,
                             float* out) noexcept {
    strata::kernels::cpu::ple_bridge::ple_gather_dequant_q4_0(
        embd_table, row_bytes, token_ids, num_tokens, dim, row_scales, out);
}

void ple_gather_dequant_iq4_nl(const uint8_t* embd_table,
                               size_t row_bytes,
                               const int32_t* token_ids,
                               size_t num_tokens,
                               size_t dim,
                               const float* row_scales,
                               float* out) noexcept {
    strata::kernels::cpu::ple_bridge::ple_gather_dequant_iq4_nl(
        embd_table, row_bytes, token_ids, num_tokens, dim, row_scales, out);
}

}  // namespace strata::q4lite
