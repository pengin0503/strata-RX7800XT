// Q4-lite / MIX hash parity against an independent indexed n-gram definition.
#include "strata/q4lite/q4_ple.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>

using strata::q4lite::PleHash;

int main() {
    std::mt19937_64 rng(33031);
    PleHash h;
    h.init(3, 8, 2, 248320, 1234, 1, 248044);
    // First and last of the second group of 16 primes, starting at 2.
    assert(h.vocab.front() == 59 && h.vocab.back() == 131);
    for (int pass = 0; pass < 240; ++pass) {
        const int n = pass % 5 == 0 ? 1 : 2 + int(rng() % 258);
        const int32_t eos = pass % 3 ? 248044 : -1;
        h.init(pass % 8 ? 3 : 5, 8, 1009, 248320, 1234, pass % 4, eos);
        if (pass % 2) {  // MIX may directly replace metadata at the same object address.
            for (auto& v : h.vocab) v = rng();
            for (auto& v : h.offset) v = rng();
            for (auto& v : h.mult) v = rng();
            h.vocab[0] = 0;
            h.vocab[1] = 1;
            h.vocab[2] = UINT64_MAX;
        }
        std::vector<int32_t> history(n + h.ngram - 1);
        for (auto& token : history) token = rng() % 4 ? int32_t(rng()) : eos;
        const int32_t* tok = history.data() + h.ngram - 1;
        std::vector<uint32_t> ref(n * h.n_heads), actual(ref.size());
        for (int i = 0; i < n; ++i) {
            bool cut = false;
            uint64_t key = uint64_t(tok[i]) * h.mult[0];
            for (int k = 1; k < h.ngram; ++k) {
                cut |= tok[i-k] == eos;
                key ^= uint64_t(cut ? eos : tok[i-k]) * h.mult[k];
                for (int j = 0; j < h.heads_per; ++j) {
                    const int head = (k-1) * h.heads_per + j;
                    const auto v = h.vocab[head];
                    ref[i * h.n_heads + head] = uint32_t((v ? key % v : 0) + h.offset[head]);
                }
            }
        }
        h.rows(tok, n, history.data(), actual.data());
        assert(ref == actual);
        std::copy_n(tok, n, actual.data());
        h.rows(reinterpret_cast<const int32_t*>(actual.data()), n, history.data(), actual.data());
        assert(ref == actual);
    }
    std::puts("PASS: Q4-lite and MIX PLE primes, EOS, mutable full-width divisors and aliasing");
}
