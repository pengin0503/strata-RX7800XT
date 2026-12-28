#pragma once
#include "glimmer_kv_slot.hpp"
#include <cstdint>

namespace strata::glimmer::kv_batch {

// Immutable addresses in the aligned prefix of the post-verify IB allocation.
// Both the compact FP16 layout and compressed global rings use these bases.
struct alignas(256) Bindings {
    struct Pair { uint64_t k, v; };
    Pair target[52];
};
static_assert(sizeof(Bindings) == 1024);

// Both tree sizes publish the same int32 path for the draft injector.
// A Tree32 path can select upper-half nodes but commits at most 16 rows.
struct Commit {
    uint64_t bindings, tree, nodes, position, count;
    int32_t width, swa_capacity, global_capacity, reserved;
};
static_assert(sizeof(Commit) == 56);

template<class Vector>
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#else
inline
#endif
void copy_lane(const Commit& args, int layer, int depth, int lane) {
    static_assert(sizeof(Vector) == 16);
    if (depth >= *reinterpret_cast<const int32_t*>(args.count)) return;
    const int node = reinterpret_cast<const int32_t*>(args.nodes)[depth];
    if (static_cast<unsigned>(node) >= static_cast<unsigned>(args.width)) return;
    const int pos = *reinterpret_cast<const int32_t*>(args.position) + depth;
    const bool swa = (layer & 3) != 3;
    const int dst = glimmer_tree_store_slot(pos, swa, swa ? args.swa_capacity : args.global_capacity);
    if (dst < 0) return;

    // One Wave32 transfers both KV heads, 512 bytes per plane.
    const auto pair = reinterpret_cast<const Bindings*>(args.bindings)->target[layer];
    const auto* tree = reinterpret_cast<const Vector*>(args.tree);
    const int src = (2 * layer * args.width + node) * 32 + lane;
    const auto k = tree[src];
    const auto v = tree[src + args.width * 32];
    reinterpret_cast<Vector*>(pair.k)[dst * 32 + lane] = k;
    reinterpret_cast<Vector*>(pair.v)[dst * 32 + lane] = v;
}

} // namespace strata::glimmer::kv_batch
