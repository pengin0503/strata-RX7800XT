// The real pool_grow, slot arithmetic and VmmRange::map_range, with VMM/stream
// primitives replaced at their boundaries. Never writes GPU memory.
#include "strata/core/vmm.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>

#define STRATA_USE_HIP 1

namespace {
constexpr int G = 16;
uint8_t memory[G * 12];
bool writable[12];
int fail_map = -1, fail_access = -1, fail_zero = -1;
int maps, fills, first_fill_after_maps;
using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
int cudaGetLastError() { return 1; }
const char* cudaGetErrorString(int) { return "injected"; }
std::vector<std::pair<uint8_t*, size_t>> pending;
int cudaMemsetAsync(uint8_t* p, int v, size_t bytes, cudaStream_t s) {
    assert(v == 0 && s == memory);
    assert(p >= memory && p + bytes <= memory + sizeof memory && bytes && bytes % G == 0);
    for (size_t i = 0; i < bytes; i += G) assert(writable[(p + i - memory) / G]);
    if (!fills) first_fill_after_maps = maps;
    if (++fills == fail_zero) return 1;
    pending.emplace_back(p, bytes);
    return cudaSuccess;
}
int cudaStreamSynchronize(cudaStream_t s) {
    assert(s == memory);
    for (const auto& [ptr, bytes] : pending) std::memset(ptr, 0, bytes);
    pending.clear();
    return cudaSuccess;
}
void expect(int lo, int hi, uint8_t value) {
    for (int i = lo * G; i < hi * G; ++i) assert(memory[i] == value);
}
}

namespace strata::core {
uint64_t vmm_granularity() { return G; }
VmmChunk vmm_chunk_new() { return 42; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t bytes) {
    assert(bytes == sizeof memory && pending.empty());
    base_ = (uintptr_t) memory;
    h_.assign(bytes / G, 0);
    std::memset(memory, 0xab, bytes);
    std::fill_n(writable, 12, false);
    maps = fills = 0;
    first_fill_after_maps = -1;
    return true;
}
void VmmRange::release() { assert(pending.empty()); }
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (i == fail_map) return false;
    assert(h && !mapped(i));
    h_[i] = h;
    ++maps;
    return true;
}
bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    const bool ok = lo != fail_access;
    for (int64_t i = lo; i < hi; ++i) {
        if (ok) writable[i] = true;
        else unmap(i);
    }
    return ok;
}
VmmChunk VmmRange::unmap(int64_t i) {
    writable[i] = false;
    return std::exchange(h_[i], 0);
}

namespace {
#include "../src/core/layer_qsa_kv_grow.inl"
}
}  // namespace strata::core

int main() {
    using namespace strata::core;
    ElasticPool p;
    p.n_slots = 8;
    p.page_size = 1;
    p.off = {0, 4 * G, 8 * G, 10 * G};
    p.per_slot = {8, 8, 4, 4};  // INT8 K, V, K-scale, V-scale
    auto take = [] { return VmmChunk{0}; };
    assert(p.range.reserve(sizeof memory));
    assert(pool_grow(p, 4, take, memory));
    std::printf("initial: maps=%d first_fill_after_maps=%d fills=%d\n", maps, first_fill_after_maps, fills);
    assert(first_fill_after_maps == 6 && maps == 6 && fills == 4);
    assert(pool_slots_mapped(p) == 4);
    assert(!pending.empty());  // no new synchronization on the success path
    cudaStreamSynchronize(memory);
    for (int i = 0; i < 12; ++i) expect(i, i + 1, writable[i] ? 0 : 0xab);
    // Only fresh runs can be cleared during growth, never the old session.
    std::memset(memory, 0xcd, sizeof memory);
    const auto old = std::vector<bool>(writable, writable + 12);
    maps = fills = 0;
    assert(pool_grow(p, 8, take, memory));
    assert(first_fill_after_maps == 6 && maps == 6 && fills == 4);
    cudaStreamSynchronize(memory);
    for (int i = 0; i < 12; ++i) expect(i, i + 1, old[i] ? 0xcd : 0);
    assert(pool_grow(p, 8, take, memory) && maps == 6 && fills == 4 && pending.empty());

    // A failed map keeps committed chunks. They must be ready before an
    // immediate retry on another stream, or before init frees the range.
    assert(p.range.reserve(sizeof memory));
    fail_map = 5;
    assert(!pool_grow(p, 8, take, memory));
    assert(maps == 5 && first_fill_after_maps == 5 && pending.empty());
    expect(0, 5, 0);
    expect(5, 12, 0xab);
    std::memset(memory, 0xee, G * 5);
    fail_map = -1;
    assert(pool_grow(p, 8, take, memory));
    cudaStreamSynchronize(memory);
    expect(0, 5, 0xee);
    expect(5, 12, 0);

    assert(p.range.reserve(sizeof memory));
    fail_access = 8;
    assert(!pool_grow(p, 8, take, memory) && pending.empty());
    assert(!p.range.mapped(8) && !p.range.mapped(9) && !p.range.mapped(10));
    expect(0, 8, 0);
    expect(8, 12, 0xab);
    fail_access = -1;

    // A failed async enqueue must not make uncleared chunks appear ready.
    assert(p.range.reserve(sizeof memory));
    fail_zero = 2;
    assert(!pool_grow(p, 4, take, memory) && pending.empty());
    assert(pool_slots_mapped(p) < 4);
    fail_zero = -1;
    assert(pool_grow(p, 4, take, memory));
    cudaStreamSynchronize(memory);
    for (int i = 0; i < 12; ++i) expect(i, i + 1, writable[i] ? 0 : 0xab);
    assert(pool_slots_mapped(p) == 4);
    std::puts("kv_pool_grow_test: PASS");
}
