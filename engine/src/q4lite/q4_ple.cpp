// src/q4lite/q4_ple.cpp - see include/strata/q4lite/q4_ple.hpp
#include "strata/q4lite/q4_ple.hpp"

#include <algorithm>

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
    for (int h = 0; h < n_heads; ++h) {
        const int global_head = ple_layer_index * n_heads + h;
        const uint64_t sz = nth_prime_after(static_cast<uint64_t>(vocab_base) - 1, global_head + 1);
        vocab.push_back(sz);
        offset.push_back(total_rows);
        total_rows += sz;
    }
}

void PleHash::rows(const int32_t* tok, int n, const int32_t* ctx, uint32_t* out) const {
    if (n <= 0 || ngram < 2 || ngram > 8) return;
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

}  // namespace strata::q4lite
