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

// Dynamic opt-in gate (default OFF) for RX 7800 XT 16 GiB VRAM-aware tight KV growth.
// Never cached in a static const and never parsed via raw atoi(getenv(...)).
[[maybe_unused]] bool kv_grow_tight_enabled() {
    const char* v = std::getenv("STRATA_KV_GROW_TIGHT");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 ||
           std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
           std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0;
}

// Step-wise VRAM-aware growth target for 16 GiB RX 7800 XT (STRATA_KV_GROW_TIGHT=1).
// Avoids wasteful 2x jumps past 64K/128K (e.g. 64K -> 80K -> 96K -> 112K -> 128K
// with +16K steps, and 128K -> 160K -> 192K -> 224K -> 256K with +32K steps, capped
// by 1.25x headroom above 64K and clamped by max_cells). Always satisfies >= needed_cells
// (up to max_cells) and aligns cleanly to page_size without signed overflow.
[[maybe_unused]] int64_t kv_grow_tight_target_cells(int64_t current_cells, int64_t needed_cells,
                                                    int64_t max_cells, int64_t page_size) {
    if (max_cells <= 0) return 0;
    const int64_t ps = page_size > 0 ? page_size : 1;
    const int64_t cur = (std::min<int64_t>)(max_cells, (std::max<int64_t>)(0, current_cells));
    const int64_t req = (std::min<int64_t>)(max_cells, (std::max<int64_t>)(0, needed_cells));
    if (req <= 0) return (std::min<int64_t>)(max_cells, ps);
    if (cur >= req) return cur;

    constexpr int64_t kTightStepTiny   = 4096;   // <= 16K
    constexpr int64_t kTightStepMedium = 16384;  // 16K..128K (+16K; 64K -> 80K = 1.25x)
    constexpr int64_t kTightStepLarge  = 32768;  // > 128K    (+32K; 128K -> 160K = 1.25x)

    int64_t step = (req <= 16384) ? kTightStepTiny
                 : (req <= 131072 ? kTightStepMedium : kTightStepLarge);
    if (cur >= 65536) {
        const int64_t quarter = cur / 4;
        if (quarter > 0 && quarter < step) step = quarter;
    }
    if (step > max_cells) step = max_cells;
    if (step < ps) step = ps;
    const int64_t step_pages = (step - 1) / ps + 1;
    step = (step_pages > max_cells / ps) ? max_cells : step_pages * ps;

    const int64_t blocks = (req - 1) / step + 1;
    int64_t target = (blocks > max_cells / step) ? max_cells : blocks * step;
    if (target < req) target = req;
    const int64_t pages = (target - 1) / ps + 1;
    target = (pages > max_cells / ps) ? max_cells : pages * ps;
    return (std::min<int64_t>)(max_cells, target);
}

// Compute exact active-range byte span for copying/zeroing KV slots without touching
// unallocated or unused tail slots past active_slots.
[[maybe_unused]] constexpr size_t kv_active_copy_bytes(int64_t active_slots, int64_t total_slots,
                                                       uint64_t bytes_per_slot) {
    if (active_slots <= 0 || total_slots <= 0 || bytes_per_slot == 0) return 0;
    const uint64_t clamped = (uint64_t) (active_slots < total_slots ? active_slots : total_slots);
    if (clamped > (uint64_t) SIZE_MAX / bytes_per_slot) return SIZE_MAX;
    return (size_t) (clamped * bytes_per_slot);
}

int64_t pool_chunks(const ElasticPool& p, size_t a, int64_t slots, uint64_t G) {
    if (G == 0 || slots <= 0 || a >= p.per_slot.size()) return 0;
    const uint64_t per = p.per_slot[a];
    if (per == 0) return 0;
    const uint64_t u_slots = (uint64_t) slots;
    if (u_slots > UINT64_MAX / per) {
        return INT64_MAX;
    }
    const uint64_t bytes = u_slots * per;
    const uint64_t chunks = bytes / G + (bytes % G != 0 ? 1ULL : 0ULL);
    return chunks > (uint64_t) INT64_MAX
        ? INT64_MAX
        : (int64_t) chunks;
}
int64_t pool_slots(const ElasticPool& p, int64_t cells) {
    if (p.page_size <= 0 || p.n_slots <= 0) return 0;
    // Clamping uses the positive-domain ceil formula without forming cells+page_size.
    return cells <= 0 ? 1 : (std::min<int64_t>)(p.n_slots, (cells - 1) / p.page_size + 1);
}
// Called on a fresh, empty VMM reservation, before its first grow.
[[maybe_unused]] void pool_start_frontier(ElasticPool& p) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return;
    p.frontier.clear();
    p.frontier.reserve(p.off.size());
    for (const uint64_t offset : p.off) p.frontier.push_back((int64_t) (offset / G));
}
/// Whole page slots every array of the pool has mapped.
int64_t pool_slots_mapped(const ElasticPool& p) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    int64_t slots = p.n_slots;
    for (size_t a = 0; a < p.off.size(); ++a) {
        if (a >= p.per_slot.size() || p.per_slot[a] == 0) return 0;
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
        const bool tracked = p.frontier.size() == p.off.size();
        int64_t c = tracked ? p.frontier[a] - c0 : 0;
        if (!tracked)
            while (c0 + c < end && p.range.mapped(c0 + c)) ++c;
        slots = (std::min<int64_t>)(slots, (int64_t) ((uint64_t) c * G / p.per_slot[a]));
    }
    return slots;
}
int64_t pool_target_slots(const ElasticPool& p, int64_t cells) {
    if (!kv_grow_tight_enabled() || p.page_size <= 0 || p.n_slots <= 0)
        return pool_slots(p, cells);
    const int64_t max_cells = (p.n_slots > INT64_MAX / p.page_size)
                                  ? INT64_MAX
                                  : p.n_slots * p.page_size;
    const int64_t mapped_slots = pool_slots_mapped(p);
    const int64_t cur_cells = (mapped_slots > INT64_MAX / p.page_size)
                                  ? max_cells
                                  : mapped_slots * p.page_size;
    const int64_t target_cells = kv_grow_tight_target_cells(cur_cells, cells, max_cells, p.page_size);
    return pool_slots(p, target_cells);
}
int64_t pool_mapped_chunks(const ElasticPool& p, uint64_t G) {
    if (p.frontier.size() != p.off.size() || G == 0) return p.range.mapped_count();
    int64_t n = 0;
    for (size_t a = 0; a < p.off.size(); ++a) n += p.frontier[a] - (int64_t) (p.off[a] / G);
    return n;
}

int64_t pool_need(const ElasticPool& p, int64_t cells, uint64_t G) {
    const int64_t slots = pool_target_slots(p, cells);
    int64_t n = 0;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
        const int64_t pc = pool_chunks(p, a, slots, G);
        const int64_t c1 = (end >= c0 && pc > end - c0) ? end : (c0 + pc);
        if (p.frontier.size() == p.off.size()) n += (std::max<int64_t>)(0, c1 - p.frontier[a]);
        else for (int64_t c = c0; c < c1; ++c) n += !p.range.mapped(c);
    }
    return n;
}

int64_t pool_shrink(ElasticPool& p, int64_t cells, uint64_t G,
                    const std::function<void(strata::core::VmmChunk)>& give) {
    const int64_t slots = pool_slots(p, cells);
    int64_t n = 0;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t arr_end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
        const int64_t pc = pool_chunks(p, a, slots, G);
        const int64_t c1 = (arr_end >= c0 && pc > arr_end - c0) ? arr_end : (c0 + pc);
        const bool tracked = p.frontier.size() == p.off.size();
        const int64_t end = tracked ? p.frontier[a] : arr_end;
        for (int64_t c = c1; c < end; ++c) {
            if (const auto h = p.range.unmap(c)) { give(h); ++n; }
            else if (tracked) p.frontier.clear();  // failed unmap can leave a stranded mapped chunk
        }
        if (p.frontier.size() == p.off.size()) p.frontier[a] = (std::min)(c1, end);
    }
    return n;
}

bool pool_grow(ElasticPool& p, int64_t cells, const std::function<strata::core::VmmChunk()>& take, cudaStream_t stream) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return false;
    const int64_t slots = pool_target_slots(p, cells);
    if (slots <= 0) return true;
    struct Runs {
        struct Run { int64_t lo, hi; };
        std::vector<Run> span;
        int64_t chunks = 0;
        void reset() { span.clear(); chunks = 0; }
        void add(int64_t lo, int64_t hi) {
            if (lo >= hi) return;
            if (!span.empty() && span.back().hi == lo) span.back().hi = hi;
            else span.push_back({lo, hi});
            chunks += hi - lo;
        }
    };
    thread_local Runs fresh;
    fresh.reset();
    // Strata 0.2.30, 5173db096: on HIP, writing the K scales before the
    // adjacent V scales were mapped could fault despite successful map/access.
    // Defer all writes for this pool. Keep our stream and coalesced fills.
    // Only newly mapped tail chunks in `fresh.span` are zeroed; previously live
    // active chunks are never overwritten or redundantly cleared.
    auto zero_fresh = [&]() {
        for (size_t i = 0; i < fresh.span.size(); ++i) {
            const auto [lo, hi] = fresh.span[i];
            if (cudaMemsetAsync(p.range.base() + (uint64_t) lo * G, 0, (size_t) ((uint64_t) (hi - lo) * G),
                                stream) == cudaSuccess) continue;
            p.frontier.clear();
            std::fprintf(stderr, "strata: the elastic K/V could not clear a chunk: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            // Do not make a failed enqueue, or an unsent fill, look initialized (both HIP and CUDA).
            (void) cudaStreamSynchronize(stream);
            for (size_t j = i; j < fresh.span.size(); ++j)
                for (int64_t c = fresh.span[j].lo; c < fresh.span[j].hi; ++c)
                    strata::core::vmm_chunk_free(p.range.unmap(c));
            return false;
        }
        return true;
    };
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t arr_end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
        const int64_t pc = pool_chunks(p, a, slots, G);
        const int64_t c1 = (arr_end >= c0 && pc > arr_end - c0) ? arr_end : (c0 + pc);
        const int64_t had = fresh.chunks;
        const bool tracked = p.frontier.size() == p.off.size();
        int64_t map_start = tracked ? p.frontier[a] : c1;
        if (tracked) {
            if (c1 <= map_start) continue;
            fresh.add(map_start, c1);
        } else {
            for (int64_t c = c0; c < c1; ++c) {
                if (!p.range.mapped(c)) {
                    if (c < map_start) map_start = c;
                    fresh.add(c, c + 1);
                }
            }
        }
        if (fresh.chunks == had) continue;
        if (!p.range.map_range(map_start, c1, take)) {
            p.frontier.clear();
            std::fprintf(stderr, "strata: the elastic K/V could not map %lld chunks (the driver has no VRAM left)\n",
                         (long long) (fresh.chunks - had));
            // map_range can commit just a prefix on OOM (both HIP and CUDA). Rebuild the runs
            // from the attempted fresh spans; never clear previously live data.
            thread_local Runs committed;
            committed.reset();
            for (const auto [lo, hi] : fresh.span) {
                committed.add(lo, (std::min)(map_start, hi));
                for (int64_t c = (std::max)(lo, map_start); c < hi; ++c)
                    if (p.range.mapped(c)) committed.add(c, c + 1);
            }
            std::swap(fresh, committed);
            if (zero_fresh()) (void) cudaStreamSynchronize(stream);
            return false;
        }
        if (tracked) p.frontier[a] = c1;
#if !defined(STRATA_USE_HIP)
        if (!zero_fresh()) return false;  // keep CUDA's per-array order
        fresh.reset();
#endif
    }
#if defined(STRATA_USE_HIP)
    return zero_fresh();  // the caller synchronizes after the last pool
#else
    return true;
#endif
}

// Only coalesce literally adjacent ranges. Padding, overlap, and pointer
// arithmetic wrap are never accepted, even if both slices belong to an arena.
[[maybe_unused]] constexpr bool kv_clear_range(uintptr_t a, size_t n, uintptr_t b, size_t m, size_t& total) {
    if (!a || !n || !m || n > UINTPTR_MAX - a || a + n != b ||
        m > UINTPTR_MAX - b || m > SIZE_MAX - n) return false;
    total = n + m;
    return true;
}
