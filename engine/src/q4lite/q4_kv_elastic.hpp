// src/q4lite/q4_kv_elastic.hpp - the elastic KV pools of the attention layers (lane Q4-ELASTIC).
//
// Every K and V pool of the 10 QSA layers is its own virtual range (core/vmm.hpp) reserved for max_ctx cells; physical 2 MiB chunks are mapped only as far as
// the context has got (all pools together, the same number of chunks each).  The addresses never move, so the captured decode graphs stay valid.  Growing takes
// chunks from a ChunkPool (the expert tier: its coldest on-card experts move to pinned RAM, q4_elastic.hpp), or from the driver when there is no tier; shrinking
// (a new context) hands them back.
#pragma once

#include "q4_elastic.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::q4lite {

// Opt-in elastic KV VRAM trim toggle (STRATA_KV_ELASTIC_TRIM=1, default OFF).
// Queried dynamically via std::getenv on every call (never static const, never raw atoi(getenv)).
inline bool kv_elastic_trim_enabled() noexcept {
    const char* v = std::getenv("STRATA_KV_ELASTIC_TRIM");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Byte span of the active cell range [0, active_cells) for a single elastic KV pool,
// strictly clamped to min(mapped_bytes, full_bytes) without uint64 overflow so resets/copies
// never touch unmapped virtual memory or unused mapped tail capacity.
inline uint64_t kv_elastic_active_bytes(int64_t active_cells,
                                        uint64_t per_cell,
                                        uint64_t mapped_bytes,
                                        uint64_t full_bytes) noexcept {
    if (active_cells <= 0 || per_cell == 0 || mapped_bytes == 0 || full_bytes == 0) return 0;
    const uint64_t cap = std::min<uint64_t>(mapped_bytes, full_bytes);
    const uint64_t cells_u = static_cast<uint64_t>(active_cells);
    if (cells_u > cap / per_cell) return cap;
    return std::min<uint64_t>(cells_u * per_cell, cap);
}

class KvElastic {
public:
    KvElastic();
    ~KvElastic();
    KvElastic(const KvElastic&) = delete;
    KvElastic& operator=(const KvElastic&) = delete;

    // one pool per entry of `pools`: bytes per position and bytes for max_ctx positions (the arrays of the KV format differ: K / V 1024 B per position in fp16,
    // their scales 16 B); init_cells are mapped now.  The source of the chunks may be null (the driver) and may be set later (set_source).
    struct Pool { uint64_t per_cell = 0, full = 0; };
    bool init(const std::vector<Pool>& pools, int64_t init_cells, std::string& err);
    void release();
    void set_source(ChunkPool* src) { src_ = src; }

    uint8_t* pool(int i) const;
    int64_t cells_mapped() const;                 // cells every pool can hold now (the smallest)
    // every pool holds at least `cells` cells (maps chunks); false: no chunk left anywhere
    bool ensure(int64_t cells, std::string& err);
    // back to the initial cells: the chunks above them go back to the source
    void shrink_to_initial();
    // Reclaims excess mapped KV chunks above max(init_chunks, chunks_for(active_cells)) and returns
    // the physical bytes released. Opt-in via STRATA_KV_ELASTIC_TRIM=1 unless force == true.
    uint64_t trim_to_fit(int64_t active_cells, bool force = false);
    // Zeros only the active cell range [0, active_cells) across every pool (skipping unused tail capacity).
    // Returns total bytes scheduled for async zeroing (0 when active_cells <= 0).
    uint64_t zero_active_range(int64_t active_cells, cudaStream_t stream = nullptr);
    // Copies only the active cell range [0, active_cells) from `src` (D2D async), skipping unused tail capacity.
    bool copy_active_from(const KvElastic& src, int64_t active_cells, cudaStream_t stream, std::string& err);
    uint64_t active_bytes(int64_t active_cells) const;
    uint64_t tail_bytes(int64_t active_cells) const;
    uint64_t mapped_bytes() const;                // physical bytes under the pools
    uint64_t full_bytes_total() const;
    std::string report() const;

private:
    struct Impl;
    Impl* p_ = nullptr;
    ChunkPool* src_ = nullptr;
};

// Safe shrink/reclaim helper for idle or reset sessions: releases excess KV VRAM above `active_cells`
// when STRATA_KV_ELASTIC_TRIM=1 (or force == true). Returns physical bytes reclaimed.
uint64_t kv_elastic_trim_to_fit(KvElastic& kv, int64_t active_cells, bool force = false);

}  // namespace strata::q4lite
