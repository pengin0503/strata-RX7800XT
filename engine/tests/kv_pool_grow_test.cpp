// The real pool_grow, slot arithmetic and VmmRange::map_range, with VMM/stream
// primitives replaced at their boundaries. Never writes GPU memory.
#include "strata/core/vmm.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cstring>
#include <functional>
#include <utility>

#define STRATA_USE_HIP 1

namespace {
constexpr int G = 16;
uint8_t memory[G * 12];
bool writable[12];
int fail_map = -1, fail_access = -1, fail_zero = -1, fail_unmap = -1;
std::vector<int> trace;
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
    trace.insert(trace.end(), {30, int((p - memory) / G), int(bytes / G)});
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
    gran_=G;access_bits_.reset((int64_t)h_.size());
    mapped_count_ = 0;
    std::memset(memory, 0xab, bytes);
    std::fill_n(writable, 12, false);
    maps = fills = 0;
    first_fill_after_maps = -1;
    return true;
}
void VmmRange::release() { assert(pending.empty()); }
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    trace.insert(trace.end(), {10, int(i)});
    if (i == fail_map) return false;
    assert(h && !mapped(i));
    h_[i] = h;
    ++mapped_count_;
    ++maps;
    return true;
}
bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    trace.insert(trace.end(), {20, int(lo), int(hi)});
    const bool ok = lo != fail_access;
    for (int64_t i = lo; i < hi; ++i) {
        if (ok) {writable[i] = true;access_bits_.set_bit(i); }
        else unmap(i);
    }
    return ok;
}
VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    trace.insert(trace.end(), {40, int(i)});
    if (i == fail_unmap) return 0;
    writable[i] = false;
    access_bits_.clear_bit(i);
    --mapped_count_;
    return std::exchange(h_[i], 0);
}

namespace {
#include "../src/core/layer_qsa_kv_grow.inl"
}
}  // namespace strata::core

// Compare real pool implementations, including which old bytes survive.
// Keep cases small enough to compare the full map/access/zero/unmap trace.
static std::vector<int> run_frontier(bool enabled, unsigned seed) {
    using namespace strata::core;
    auto take = [] { return VmmChunk{0}; };
    ElasticPool p;
    p.n_slots = 8;
    p.page_size = 1;
    p.off = {0, 4 * G, 8 * G, 10 * G};
    p.per_slot = {8, 8, 4, 4};
    assert(p.range.reserve(sizeof memory));
    if (enabled) pool_start_frontier(p);
    assert(pool_grow(p, 3, take, memory));
    assert(p.frontier.empty() != enabled);
    cudaStreamSynchronize(memory);
    trace.clear();
    std::mt19937 rng(seed);
    for (int t = 0; t < 60; ++t) {
        // One injected driver failure per transition. On a failed access,
        // the mock models a successful rollback unmap, as in the base test.
        const unsigned fault = rng() % 10;
        fail_map = fault == 1 ? int(rng() % 12) : -1;
        fail_access = fault == 2 ? int(rng() % 12) : -1;
        fail_zero = fault == 3 ? fills + 1 : -1;
        fail_unmap = fault == 4 ? int(rng() % 12) : -1;
        const int cells = int(rng() % 9);
        trace.push_back(int(pool_slots_mapped(p)));
        trace.push_back(int(pool_need(p, cells, G)));
        assert(pool_mapped_chunks(p, G) == p.range.mapped_count());
        if (rng() % 2) {
            trace.push_back(int(pool_grow(p, cells, take, memory)));
            cudaStreamSynchronize(memory);
        } else {
            trace.push_back(int(pool_shrink(p, cells, G, [](VmmChunk h) { assert(h == 42); })));
        }
        for (int i = 0; i < 12; ++i) {
            trace.push_back(int(p.range.mapped(i)));
            for (int j = 0; j < G; ++j) trace.push_back(memory[i * G + j]);
            // A later grow must not clear a page that survived from this session.
            if (p.range.mapped(i)) std::memset(memory + i * G, 0xc3 + t, G);
        }
    }
    fail_map = fail_access = fail_zero = fail_unmap = -1;
    return trace;
}

int main() {
    using namespace strata::core;
    ElasticPool p;
    p.n_slots = 8;
    p.page_size = 1;
    p.off = {0, 4 * G, 8 * G, 10 * G};
    p.per_slot = {8, 8, 4, 4};  // INT8 K, V, K-scale, V-scale
    auto take = [] { return VmmChunk{0}; };
    {
        ElasticPool bounds;
        bounds.page_size = 4;
        bounds.n_slots = 262144;
        assert(pool_slots(bounds, INT64_MAX) == bounds.n_slots);
        assert(pool_slots(bounds, INT64_MIN) == 1);
        assert(pool_slots(bounds, 1048575) == bounds.n_slots);
        assert(pool_slots(bounds, 5) == 2 && pool_slots(bounds, 4) == 1);
    }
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
    {
        size_t size = 999;
        assert(kv_clear_range(4, 8, 12, 16, size) && size == 24);
        assert(!kv_clear_range(4, 8, 13, 16, size)); // gap
        assert(!kv_clear_range(4, 8, 11, 16, size)); // overlap
        assert(!kv_clear_range(0, 8, 8, 16, size));  // null
        assert(!kv_clear_range(4, 0, 4, 16, size));
        assert(!kv_clear_range(UINTPTR_MAX - 4, 4, UINTPTR_MAX, 1, size));
        assert(!kv_clear_range(UINTPTR_MAX - 3, 8, 4, 8, size));
    }
    for (unsigned seed = 0; seed < 320; ++seed) {
        const auto baseline = run_frontier(false, seed);
        const auto frontier = run_frontier(true, seed);
        assert(baseline == frontier);
    }
    std::puts("kv_pool_grow_test: PASS (19,200 differential transitions)");
}
