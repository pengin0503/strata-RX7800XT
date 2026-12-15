// Included inside strata::core (layer_qsa_kv.inl and the host VMM test).
// Wave 2 Lane 6: zero-stall fast path, tight unmapped sub-range mapping (skips already-mapped
// prefix chunks), and unified RX 7800 XT VRAM cap preflight (0-SSD unintended spill invariant).
struct ElasticPool {
    strata::core::VmmRange range;
    std::vector<uint64_t> off, per_slot;   // each array's offset in the range (whole chunks) and bytes per page slot
    int64_t n_slots = 0, page_size = 0;
};

int64_t pool_chunks(const ElasticPool& p, size_t a, int64_t slots) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0 || slots <= 0 || a >= p.per_slot.size()) return 0;
    return (int64_t) (((uint64_t) slots * p.per_slot[a] + G - 1) / G);
}
int64_t pool_slots(const ElasticPool& p, int64_t cells) {
    if (p.page_size <= 0 || p.n_slots <= 0) return 0;
    return std::min<int64_t>(p.n_slots, std::max<int64_t>((cells + p.page_size - 1) / p.page_size, 1));
}
/// Whole page slots every array of the pool has mapped.
int64_t pool_slots_mapped(const ElasticPool& p) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    int64_t slots = p.n_slots;
    for (size_t a = 0; a < p.off.size(); ++a) {
        if (p.per_slot[a] == 0) return 0;
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
        int64_t c = 0;
        while (c0 + c < end && p.range.mapped(c0 + c)) ++c;
        slots = std::min<int64_t>(slots, (int64_t) ((uint64_t) c * G / p.per_slot[a]));
    }
    return slots;
}
/// Incremental unmapped VMM chunks required to cover `cells` in this pool.
int64_t pool_need_chunks(const ElasticPool& p, int64_t cells) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    const int64_t slots = pool_slots(p, cells);
    int64_t need = 0;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t c1 = c0 + pool_chunks(p, a, slots);
        for (int64_t c = c0; c < c1; ++c) need += !p.range.mapped(c);
    }
    return need;
}
/// Overflow-safe VRAM cap preflight for zero-spill (0-SSD) elastic KV growth.
/// Returns true if `vram_cap_bytes == 0` (uncapped) or if `current_mapped_bytes + need * G <= vram_cap_bytes`.
bool pool_growth_fits_vram_cap(const ElasticPool& p, int64_t cells,
                               uint64_t current_mapped_bytes, uint64_t vram_cap_bytes) {
    if (vram_cap_bytes == 0u) return true;
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return false;
    const int64_t need = pool_need_chunks(p, cells);
    if (need <= 0) return current_mapped_bytes <= vram_cap_bytes;
    const uint64_t u_need = static_cast<uint64_t>(need);
    if (current_mapped_bytes > vram_cap_bytes) return false;
    const uint64_t headroom = vram_cap_bytes - current_mapped_bytes;
    return u_need <= headroom / G;
}
bool pool_grow(ElasticPool& p, int64_t cells, const std::function<strata::core::VmmChunk()>& take, cudaStream_t stream) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return false;
    const int64_t slots = pool_slots(p, cells);
    thread_local std::vector<int64_t> fresh;
    fresh.clear();
    // Strata 0.2.30, 5173db096: on HIP, writing the K scales before the
    // adjacent V scales were mapped could fault despite successful map/access.
    // Defer all writes for this pool. Keep our stream and coalesced fills.
    auto zero_fresh = [&]() {
        size_t i = 0;
        while (i < fresh.size()) {
            const size_t first = i;
            const int64_t run_start = fresh[i++];
            while (i < fresh.size() && fresh[i] == fresh[i - 1] + 1) ++i;
            const size_t span_bytes = (size_t) ((uint64_t) (i - first) * G);
            if (cudaMemsetAsync(p.range.base() + (uint64_t) run_start * G, 0, span_bytes, stream) != cudaSuccess) {
                std::fprintf(stderr, "strata: the elastic K/V could not clear a chunk: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
#if defined(STRATA_USE_HIP)
                // A retry skips mapped chunks. Do not leave a failed enqueue
                // or a later, not-yet-issued fill looking initialized.
                (void) cudaStreamSynchronize(stream);
                for (size_t j = first; j < fresh.size(); ++j)
                    strata::core::vmm_chunk_free(p.range.unmap(fresh[j]));
#endif
                return false;
            }
        }
        return true;
    };
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G), c1 = c0 + pool_chunks(p, a, slots);
        const size_t had = fresh.size();
        if (c1 > c0) fresh.reserve(had + (size_t) (c1 - c0));
        int64_t lo_fresh = -1, hi_fresh = -1;
        for (int64_t c = c0; c < c1; ++c) {
            if (!p.range.mapped(c)) {
                if (lo_fresh < 0) lo_fresh = c;
                hi_fresh = c + 1;
                fresh.push_back(c);
            }
        }
        if (fresh.size() == had) continue;
        // Map only the tight unmapped sub-range [lo_fresh, hi_fresh) to skip already-mapped prefix chunks.
        if (!p.range.map_range(lo_fresh, hi_fresh, take)) {
            std::fprintf(stderr, "strata: the elastic K/V could not map %zu chunks (the driver has no VRAM left)\n",
                         fresh.size() - had);
#if defined(STRATA_USE_HIP)
            // map_range may commit a prefix on OOM or roll back an entire
            // failed access run. Clear only what survived before retry/free.
            fresh.erase(std::remove_if(fresh.begin() + had, fresh.end(),
                        [&](int64_t c) { return !p.range.mapped(c); }), fresh.end());
            if (zero_fresh()) (void) cudaStreamSynchronize(stream);
#endif
            return false;
        }
#if !defined(STRATA_USE_HIP)
        if (!zero_fresh()) return false;  // keep CUDA's per-array order
        fresh.clear();
#endif
    }
    if (fresh.empty()) return true;  // zero-stall no-op when all required chunks are already resident
#if defined(STRATA_USE_HIP)
    return zero_fresh();  // the caller synchronizes after the last pool
#else
    return true;
#endif
}
/// Cap-enforced elastic KV growth: fails closed before mapping any chunk if growth would exceed `vram_cap_bytes`.
bool pool_grow_capped(ElasticPool& p, int64_t cells, const std::function<strata::core::VmmChunk()>& take,
                      cudaStream_t stream, uint64_t current_mapped_bytes, uint64_t vram_cap_bytes) {
    if (!pool_growth_fits_vram_cap(p, cells, current_mapped_bytes, vram_cap_bytes)) {
        return false;
    }
    return pool_grow(p, cells, take, stream);
}
