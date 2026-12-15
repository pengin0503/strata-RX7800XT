// include/strata/core/graph.hpp - P2.S5: the GraphRegistry + Roadmap #18 shape-specific LRU cache.
//
// `GraphRegistry`: capture/replay wrappers keyed by `ShapeGraphKey`
// `(n_tok, kv_bucket, residency_gen, spec_mode, active_lora_hash, layer_family, ptr_signature)`
// (with legacy `(layer_type, n_tokens)` overloads preserved), static input/output buffers at fixed addresses,
// bounded LRU eviction, and safe invalidation on residency-gen / KV-grow / pointer changes.
//
// Key invariants (measured in `bench/micro/graph_capture.cu`):
// 1. Wait polls an event (`wait_ms`), never a raw memory spin (driver must flush submission).
// 2. Dynamic per-step values (position, page-table base, token id) must live in device buffers,
//    never baked kernel arguments.
// 3. Buffers touched by captured bodies must stay at fixed addresses for the lifetime of the graph.
#pragma once

#include "strata/core/batch_graph_key.hpp"

#include <cstdint>
#include <functional>
#include <list>
#include <string>
#include <unordered_map>

#include <cuda_runtime.h>

namespace strata::core {

/// The two attention families.  `docs/semantics.md`: 36 GDN layers and 12 QSA, at indices 3, 7, ... 47.
enum class LayerType : int { GDN = 0, QSA = 1 };
inline const char* to_string(LayerType t) { return t == LayerType::GDN ? "GDN" : "QSA"; }

/// One recorded graph.  Move-only: owns a `cudaGraphExec_t` and completion event.
class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept;

    /// Start recording everything the caller launches into `stream`.
    bool begin(void* stream, std::string& err);

    /// Stop recording, instantiate, and record the completion event.
    bool end(void* stream, std::string& err);

    /// Replay.  Does not synchronise.
    bool launch(void* stream, std::string& err) const;

    /// Tight fire-and-forget replay: launches the graph without recording `done_`.
    bool launch_async(void* stream, std::string& err) const;

    /// Poll `done_` until it completes or `timeout_ms` elapses.
    bool wait_ms(int timeout_ms) const;

    size_t nodes() const { return nodes_; }
    bool valid() const { return exec_ != nullptr; }
    bool in_flight() const noexcept { return in_flight_; }

private:
    friend class GraphRegistry;
    bool begin_unchecked(void* stream, std::string& err);
    bool end_unchecked(void* stream, std::string& err);
    bool launch_unchecked(void* stream, std::string& err) const;
    bool launch_async_unchecked(void* stream, std::string& err) const;
    void clear_in_flight() const noexcept { in_flight_ = false; }
    void reset();

    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    cudaEvent_t done_ = nullptr;
    size_t nodes_ = 0;
    mutable bool in_flight_ = false;
};

/// Capture-once, replay-many, bounded multi-shape LRU registry.
class GraphRegistry {
public:
    explicit GraphRegistry(void* stream,
                           size_t max_shapes = kShapeGraphDefaultMaxShapes,
                           uint64_t vram_budget_bytes = kShapeGraphDefaultMetaBudgetBytes,
                           uint64_t vram_cap_bytes = kShapeGraphDisplayVramCapBytes)
        : stream_(stream),
          max_shapes_(max_shapes),
          vram_budget_bytes_(vram_budget_bytes),
          vram_cap_bytes_(vram_cap_bytes) {}

    ~GraphRegistry() { invalidate_all(); }
    GraphRegistry(const GraphRegistry&) = delete;
    GraphRegistry& operator=(const GraphRegistry&) = delete;

    /// Legacy capture entrypoint keyed by `(type, n_tokens)`.
    bool record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err);

    /// Shape-specific capture entrypoint with bounded LRU eviction and VRAM-cap safety.
    bool record_shape(const ShapeGraphKey& key,
                      const std::function<void()>& body,
                      std::string& err,
                      uint64_t est_vram_bytes = 256ULL * 1024ULL,
                      uint64_t live_vram_used_bytes = 0u);

    const CapturedGraph* find(LayerType type, int n_tokens) const;
    const CapturedGraph* find_shape(const ShapeGraphKey& key) const;

    /// Launch and wait, in that order, the two things the host loop does per layer.
    bool launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const;
    bool launch_shape(const ShapeGraphKey& key, int timeout_ms, std::string& err) const;
    /// Tight async replay for pipelined decode/verify streams (no per-launch event record or wait).
    /// `sync_before_destroy()` automatically synchronizes the stream before eviction or teardown.
    bool launch_shape_async(const ShapeGraphKey& key, std::string& err) const;

    /// Safe invalidation hooks (residency generation, KV-grow, pointer changes, LoRA switch).
    void invalidate_all();
    size_t invalidate_residency_gen(uint64_t current_residency_gen);
    size_t invalidate_kv_grow(uint32_t min_valid_kv_bucket);
    size_t invalidate_ptr_signature(uint64_t current_ptr_signature);
    size_t invalidate_lora(uint64_t current_lora_hash);

    size_t invalidate_kv_grow_or_ptr(uint32_t min_valid_kv_bucket, uint64_t current_ptr_signature);

    void set_max_shapes(size_t max_shapes);
    void set_vram_budget_bytes(uint64_t bytes);
    void set_vram_cap_bytes(uint64_t bytes) { vram_cap_bytes_ = bytes; }

    size_t size() const { return graphs_.size(); }
    /// How many times a BODY was actually captured.
    size_t captures() const { return captures_; }
    size_t evictions() const { return evictions_; }
    size_t invalidations() const { return invalidations_; }
    uint64_t current_vram_bytes() const { return current_vram_bytes_; }

private:
    struct Entry {
        CapturedGraph graph;
        std::list<ShapeGraphKey>::iterator lru_it;
        uint64_t est_vram_bytes = 0u;
    };

    static ShapeGraphKey make_legacy_key(LayerType type, int n_tokens) noexcept {
        ShapeGraphKey k{};
        k.n_tok = n_tokens;
        k.layer_family = static_cast<uint8_t>(static_cast<int>(type) + 1);
        return k;
    }

    const CapturedGraph* find_shape_unchecked(const ShapeGraphKey& key) const;
    bool launch_and_wait(const CapturedGraph* g, int timeout_ms, std::string& err) const;
    bool any_in_flight() const noexcept;
    void sync_before_destroy() const;
    void clear_mru() const noexcept {
        has_mru_ = false;
        mru_graph_ = nullptr;
    }
    void evict_to_fit(size_t max_entries, uint64_t max_vram_bytes);

    template <typename Pred>
    size_t invalidate_matching(Pred&& pred);

    void* stream_ = nullptr;
    size_t max_shapes_ = kShapeGraphDefaultMaxShapes;
    uint64_t vram_budget_bytes_ = kShapeGraphDefaultMetaBudgetBytes;
    uint64_t vram_cap_bytes_ = kShapeGraphDisplayVramCapBytes;
    mutable std::list<ShapeGraphKey> lru_order_;
    std::unordered_map<ShapeGraphKey, Entry, ShapeGraphKeyHash> graphs_;
    mutable bool has_mru_ = false;
    mutable ShapeGraphKey mru_key_{};
    mutable const CapturedGraph* mru_graph_ = nullptr;
    uint64_t current_vram_bytes_ = 0u;
    size_t captures_ = 0;
    size_t evictions_ = 0;
    size_t invalidations_ = 0;
};

}  // namespace strata::core
