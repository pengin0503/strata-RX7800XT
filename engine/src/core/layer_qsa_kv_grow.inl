// Included inside strata::core (layer_qsa_kv.inl and the host VMM test).
struct ElasticPool {
    strata::core::VmmRange range;
    std::vector<uint64_t> off, per_slot;   // each array's offset in the range (whole chunks) and bytes per page slot
    int64_t n_slots = 0, page_size = 0;
    // An empty vector means "scan the actual mappings". Otherwise each entry
    // is an absolute first unmapped chunk, and all later chunks in that plane
    // are unmapped too. Only the successful growth/trim paths may move it.
    std::vector<int64_t> frontier;
};

int64_t pool_chunks(const ElasticPool& p, size_t a, int64_t slots, uint64_t G) {
    if (G == 0 || slots <= 0 || a >= p.per_slot.size()) return 0;
    return (int64_t) (((uint64_t) slots * p.per_slot[a] + G - 1) / G);
}
int64_t pool_slots(const ElasticPool& p, int64_t cells) {
    if (p.page_size <= 0 || p.n_slots <= 0) return 0;
    return std::min<int64_t>(p.n_slots, std::max<int64_t>((cells + p.page_size - 1) / p.page_size, 1));
}
// Called on a fresh, empty VMM reservation, before its first grow.
[[maybe_unused]] void pool_start_frontier(ElasticPool& p) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return;
    p.frontier.reserve(p.off.size());
    for (const uint64_t offset : p.off) p.frontier.push_back((int64_t) (offset / G));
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
        int64_t c = p.frontier.empty() ? 0 : p.frontier[a] - c0;
        if (p.frontier.empty())
            while (c0 + c < end && p.range.mapped(c0 + c)) ++c;
        slots = std::min<int64_t>(slots, (int64_t) ((uint64_t) c * G / p.per_slot[a]));
    }
    return slots;
}
int64_t pool_mapped_chunks(const ElasticPool& p, uint64_t G) {
    if (p.frontier.empty() || G == 0) return p.range.mapped_count();
    int64_t n = 0;
    for (size_t a = 0; a < p.off.size(); ++a) n += p.frontier[a] - (int64_t) (p.off[a] / G);
    return n;
}

int64_t pool_need(const ElasticPool& p, int64_t cells, uint64_t G) {
    const int64_t slots = pool_slots(p, cells);
    int64_t n = 0;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G), c1 = c0 + pool_chunks(p, a, slots, G);
        if (!p.frontier.empty()) n += std::max<int64_t>(0, c1 - p.frontier[a]);
        else for (int64_t c = c0; c < c1; ++c) n += !p.range.mapped(c);
    }
    return n;
}

int64_t pool_shrink(ElasticPool& p, int64_t cells, uint64_t G,
                    const std::function<void(strata::core::VmmChunk)>& give) {
    const int64_t slots = pool_slots(p, cells);
    int64_t n = 0;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c1 = (int64_t) (p.off[a] / G) + pool_chunks(p, a, slots, G);
        const bool tracked = !p.frontier.empty();
        const int64_t end = tracked ? p.frontier[a] :
            (a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks());
        for (int64_t c = c1; c < end; ++c) {
            if (const auto h = p.range.unmap(c)) { give(h); ++n; }
            else if (tracked) p.frontier.clear();  // failed unmap can leave a stranded mapped chunk
        }
        if (!p.frontier.empty()) p.frontier[a] = std::min(c1, end);
    }
    return n;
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
                p.frontier.clear();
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
        const int64_t c0 = (int64_t) (p.off[a] / G), c1 = c0 + pool_chunks(p, a, slots, G);
        const size_t had = fresh.size();
        const bool tracked = !p.frontier.empty();
        const int64_t start = tracked ? p.frontier[a] : c0;
        if (c1 > start) fresh.reserve(had + (size_t) (c1 - start));
        for (int64_t c = start; c < c1; ++c)
            if (tracked || !p.range.mapped(c)) fresh.push_back(c);
        if (fresh.size() == had) continue;
        if (!p.range.map_range(start, c1, take)) {
            p.frontier.clear();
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
        if (tracked) p.frontier[a] = c1;
#if !defined(STRATA_USE_HIP)
        if (!zero_fresh()) return false;  // keep CUDA's per-array order
        fresh.clear();
#endif
    }
#if defined(STRATA_USE_HIP)
    return zero_fresh();  // the caller synchronizes after the last pool
#else
    return true;
#endif
}
