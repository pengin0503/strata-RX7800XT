#include "strata/core/checkpoint_dma_ring.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace strata::core;

int main() {
    int checks = 0;
    auto check = [&](bool ok, const char* what) {
        ++checks;
        if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
    };
    constexpr size_t B = kCheckpointDmaPiece;
    for (size_t n : {size_t(0), size_t(1), B - 1, B, B + 1, 2*B-1, 2*B, 2*B+1, 3*B-1, 5*B+123, 33*B+1}) {
        std::vector<uint8_t> src(n), dst(n), bounce(checkpoint_dma_pinned_bytes(n));
        for (size_t i = 0; i < n; ++i) src[i] = uint8_t(i * 7 + i / 4093);
        struct Job { uint8_t* p = nullptr; size_t offset = 0, bytes = 0; } pending[2];
        size_t submitted = 0, waited = 0;
        check(checkpoint_dma_ring_fill(dst.data(), bounce.data(), n,
            [&](size_t slot, uint8_t* p, size_t off, size_t bytes) {
                check(!pending[slot].p, "never overwrite unresolved DMA");
                check(p >= bounce.data() && p + bytes <= bounce.data() + bounce.size(), "exact bounce bound");
                check(off == submitted && bytes <= B && off + bytes <= n, "exact ordered transfer extent");
                pending[slot] = {p, off, bytes}; submitted += bytes; return true;
            },
            [&](size_t slot) {
                auto& j = pending[slot];
                check(j.p != nullptr, "wait has matching submission");
                std::memcpy(j.p, src.data()+j.offset, j.bytes);
                j.p = nullptr; ++waited; return true;
            }), "ring succeeds");
        check(dst == src && submitted == n && waited == (n+B-1)/B, "exact bytes and one wait per piece");
        check(!pending[0].p && !pending[1].p, "no outstanding copy on success");
        check(bounce.size() <= 8u * 1024u * 1024u, "bound independent of model state");
    }
    // Failure in every submission and wait: return without pretending
    // later pieces completed. Runtime caller drains before buffer reuse.
    for (size_t fail = 1; fail <= 7; ++fail) {
        for (bool fail_wait : {false, true}) {
            const size_t n = 6*B+1;
            std::vector<uint8_t> dst(n, 0xcc), bounce(2*B, 0x42);
            size_t launches = 0, waits = 0;
            const bool ok = checkpoint_dma_ring_fill(dst.data(), bounce.data(), n,
                [&](size_t, uint8_t*, size_t, size_t) { return ++launches != fail || fail_wait; },
                [&](size_t) { return ++waits != fail || !fail_wait; });
            check(!ok, "DMA errors fail closed");
            check(fail_wait ? waits == fail : launches == fail, "stops at failing operation");
            check(dst.back() == 0xcc, "does not publish incomplete trailing cell");
        }
    }
    std::printf("checkpoint_dma_ring_test: %d checks\n", checks);
}
