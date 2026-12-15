// src/core/graph.cpp - P2.S5: the GraphRegistry implementation + Roadmap #18 shape-specific LRU cache.
#include "strata/core/graph.hpp"
#include "strata/core/pending_cuda_error.hpp"

#include "strata/platform/cpu_relax.hpp"

#include <chrono>
#include <cstdio>

namespace strata::core {
namespace {

bool fail(std::string& err, const char* what, cudaError_t e) {
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// Strict Win11 ROCm 10 HIP Graph OFF guard (STRATA_HIP_GRAPH=0) to prevent
// 0xC0000374 heap corruption during capture, instantiation, or teardown.
// Guarded to HIP builds only so CUDA (e.g. RTX 3060 sm_86) graphs are never blocked.
bool hip_graph_blocked(std::string& err) {
#if (defined(_WIN32) && defined(STRATA_USE_HIP)) || (defined(_WIN32) && defined(__HIP_PLATFORM_AMD__))
    err = "HIP graphs are strictly disabled on Windows 11 ROCm 10 (STRATA_HIP_GRAPH=0)";
    return true;
#elif defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    if (hip_graph_explicitly_disabled()) {
        err = "HIP graph capture/launch is disabled by STRATA_HIP_GRAPH=0";
        return true;
    }
    return false;
#else
    (void) err;
    return false;
#endif
}

}  // namespace

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        exec_ = o.exec_;
        done_ = o.done_;
        nodes_ = o.nodes_;
        in_flight_ = o.in_flight_;
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.done_ = nullptr;
        o.nodes_ = 0;
        o.in_flight_ = false;
    }
    return *this;
}

void CapturedGraph::reset() {
    // Destroy exec before graph and event; guard every handle for null.
    if (exec_ != nullptr) { cudaGraphExecDestroy(exec_); exec_ = nullptr; }
    if (graph_ != nullptr) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    if (done_ != nullptr) { cudaEventDestroy(done_); done_ = nullptr; }
    nodes_ = 0;
    in_flight_ = false;
}

bool CapturedGraph::begin(void* stream, std::string& err) {
    if (hip_graph_blocked(err)) return false;
    return begin_unchecked(stream, err);
}

bool CapturedGraph::begin_unchecked(void* stream, std::string& err) {
    if (graph_ != nullptr || exec_ != nullptr || done_ != nullptr) {
        err = "begin: this CapturedGraph is already recorded";
        return false;
    }
    (void) strata::core::take_pending_cuda_error("CapturedGraph::begin_unchecked");
    const cudaError_t e = cudaStreamBeginCapture((cudaStream_t) stream, cudaStreamCaptureModeThreadLocal);
    return e == cudaSuccess ? true : fail(err, "cudaStreamBeginCapture", e);
}

bool CapturedGraph::end(void* stream, std::string& err) {
    if (hip_graph_blocked(err)) { reset(); return false; }
    return end_unchecked(stream, err);
}

bool CapturedGraph::end_unchecked(void* stream, std::string& err) {
    cudaError_t e = cudaStreamEndCapture((cudaStream_t) stream, &graph_);
    if (e != cudaSuccess || graph_ == nullptr) {
        reset();
        return e != cudaSuccess ? fail(err, "cudaStreamEndCapture", e)
                                : (err = "end: cudaStreamEndCapture returned null graph", false);
    }

    nodes_ = 0;
    e = cudaGraphGetNodes(graph_, nullptr, &nodes_);
    if (e != cudaSuccess) { reset(); return fail(err, "cudaGraphGetNodes", e); }
    if (nodes_ == 0) {
        reset();
        err = "end: the capture recorded ZERO nodes - the body launched nothing";
        return false;
    }

    e = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
    // Template graph_ is no longer needed once instantiated; release its host/driver memory immediately.
    cudaGraphDestroy(graph_);
    graph_ = nullptr;
    if (e != cudaSuccess || exec_ == nullptr) {
        reset();
        return e != cudaSuccess ? fail(err, "cudaGraphInstantiate", e)
                                : (err = "end: cudaGraphInstantiate returned null exec", false);
    }

    e = cudaEventCreateWithFlags(&done_, cudaEventDisableTiming);
    if (e != cudaSuccess || done_ == nullptr) {
        reset();
        return e != cudaSuccess ? fail(err, "cudaEventCreateWithFlags", e)
                                : (err = "end: cudaEventCreateWithFlags returned null event", false);
    }
    return true;
}

bool CapturedGraph::launch(void* stream, std::string& err) const {
    if (hip_graph_blocked(err)) return false;
    return launch_unchecked(stream, err);
}

bool CapturedGraph::launch_async(void* stream, std::string& err) const {
    if (hip_graph_blocked(err)) return false;
    return launch_async_unchecked(stream, err);
}

bool CapturedGraph::launch_async_unchecked(void* stream, std::string& err) const {
    if (exec_ == nullptr) { err = "launch: not recorded"; return false; }
    const cudaError_t e = cudaGraphLaunch(exec_, (cudaStream_t) stream);
    if (e != cudaSuccess) return fail(err, "cudaGraphLaunch", e);
    in_flight_ = true;
    return true;
}

bool CapturedGraph::launch_unchecked(void* stream, std::string& err) const {
    if (exec_ == nullptr || done_ == nullptr) { err = "launch: not recorded"; return false; }
    cudaError_t e = cudaGraphLaunch(exec_, (cudaStream_t) stream);
    if (e != cudaSuccess) return fail(err, "cudaGraphLaunch", e);
    in_flight_ = true;
    e = cudaEventRecord(done_, (cudaStream_t) stream);
    return e == cudaSuccess ? true : fail(err, "cudaEventRecord", e);
}

bool CapturedGraph::wait_ms(int timeout_ms) const {
    if (done_ == nullptr) return false;
    const int clamped_ms = timeout_ms < 0 ? 0 : timeout_ms;
    // Fast-path completion check before touching steady_clock::now().
    const cudaError_t q0 = cudaEventQuery(done_);
    if (q0 == cudaSuccess) { in_flight_ = false; return true; }
    if (q0 != cudaErrorNotReady || clamped_ms == 0) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(clamped_ms);
    uint32_t polls = 0u;
    for (;;) {
        for (int i = 0; i < 64; ++i) strata_cpu_pause();
        const cudaError_t q = cudaEventQuery(done_);
        if (q == cudaSuccess) { in_flight_ = false; return true; }
        if (q != cudaErrorNotReady) return false;
        if ((++polls & 15u) == 0u && std::chrono::steady_clock::now() >= deadline) return false;
    }
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    return record_shape(make_legacy_key(type, n_tokens), body, err);
}

bool GraphRegistry::record_shape(const ShapeGraphKey& key,
                                 const std::function<void()>& body,
                                 std::string& err,
                                 uint64_t est_vram_bytes,
                                 uint64_t live_vram_used_bytes) {
    if (hip_graph_blocked(err)) return false;
    if (!body) { err = "record: null capture body"; return false; }
    if (key.n_tok <= 0) { err = "record: n_tokens must be positive"; return false; }

    // Dynamic STRATA_HIP_GRAPH_MAX_SHAPES cap & bounded 15360 MiB VRAM safety (checked before cache hit).
    const size_t env_max = shape_graph_max_shapes(max_shapes_);
    const size_t effective_max = (max_shapes_ == 0u || env_max == 0u)
        ? 0u
        : (env_max < max_shapes_ ? env_max : max_shapes_);
    if (effective_max == 0u) {
        err = "record_shape: shape graph cache disabled (STRATA_HIP_GRAPH_MAX_SHAPES=0); use eager fallback";
        return false;
    }

    // Cache hit: promote to MRU without recapturing.
    const auto hit = graphs_.find(key);
    if (hit != graphs_.end()) {
        if (hit->second.lru_it != lru_order_.begin()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, hit->second.lru_it);
        }
        mru_key_ = key;
        mru_graph_ = &hit->second.graph;
        has_mru_ = true;
        if (graphs_.size() > effective_max || current_vram_bytes_ > vram_budget_bytes_) {
            evict_to_fit(effective_max, vram_budget_bytes_);
        }
        return true;
    }

    const uint64_t non_graph_vram = (live_vram_used_bytes > current_vram_bytes_)
        ? (live_vram_used_bytes - current_vram_bytes_)
        : 0u;
    if (est_vram_bytes > vram_budget_bytes_ || est_vram_bytes > vram_cap_bytes_ ||
        (live_vram_used_bytes > 0u &&
         (non_graph_vram > vram_cap_bytes_ ||
          est_vram_bytes > vram_cap_bytes_ - non_graph_vram))) {
        err = "record_shape: graph exceeds bounded VRAM cap; use eager fallback";
        return false;
    }

    // Compute target VRAM budget for existing entries so instantiating the new graph stays within
    // both vram_budget_bytes_ and the 15360 MiB display cap without a peak-VRAM spike.
    uint64_t target_existing_vram = vram_budget_bytes_ - est_vram_bytes;
    if (live_vram_used_bytes > 0u) {
        const uint64_t cap_headroom = vram_cap_bytes_ - non_graph_vram - est_vram_bytes;
        if (cap_headroom < target_existing_vram) target_existing_vram = cap_headroom;
    }

    // Evict LRU entries BEFORE stream capture & cudaGraphInstantiate so we never spike past 15360 MiB
    // and never call cudaStreamSynchronize while stream capture is active.
    evict_to_fit(effective_max - 1u, target_existing_vram);

    CapturedGraph g;
    if (!g.begin_unchecked(stream_, err)) return false;
    struct CaptureAbortGuard {
        cudaStream_t s;
        bool active = true;
        ~CaptureAbortGuard() {
            if (active) {
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(s, &junk);
                if (junk != nullptr) (void) cudaGraphDestroy(junk);
            }
        }
    } abort_guard{(cudaStream_t) stream_, true};
    body();
    const cudaError_t body_err = cudaGetLastError();
    if (body_err != cudaSuccess) {
        return fail(err, "the capture body left a CUDA error", body_err);
    }
    abort_guard.active = false;
    if (!g.end_unchecked(stream_, err)) return false;

    lru_order_.push_front(key);
    const auto ins = graphs_.emplace(key, Entry{std::move(g), lru_order_.begin(), est_vram_bytes});
    mru_key_ = key;
    mru_graph_ = &ins.first->second.graph;
    has_mru_ = true;
    current_vram_bytes_ += est_vram_bytes;
    ++captures_;
    return true;
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    return find_shape(make_legacy_key(type, n_tokens));
}

const CapturedGraph* GraphRegistry::find_shape_unchecked(const ShapeGraphKey& key) const {
    if (has_mru_ && key == mru_key_) return mru_graph_;
    const auto it = graphs_.find(key);
    if (it == graphs_.end()) return nullptr;
    if (it->second.lru_it != lru_order_.begin()) {
        lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
    }
    mru_key_ = key;
    mru_graph_ = &it->second.graph;
    has_mru_ = true;
    return &it->second.graph;
}

const CapturedGraph* GraphRegistry::find_shape(const ShapeGraphKey& key) const {
    if (hip_graph_explicitly_disabled() || max_shapes_ == 0u || shape_graph_max_shapes(max_shapes_) == 0u) {
        return nullptr;
    }
    return find_shape_unchecked(key);
}

bool GraphRegistry::launch_and_wait(const CapturedGraph* g, int timeout_ms, std::string& err) const {
    if (!g->launch_unchecked(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
    return true;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    if (hip_graph_blocked(err)) return false;
    const CapturedGraph* g = (max_shapes_ == 0u || shape_graph_max_shapes(max_shapes_) == 0u)
        ? nullptr
        : find_shape_unchecked(make_legacy_key(type, n_tokens));
    if (g == nullptr) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
        err = buf;
        return false;
    }
    return launch_and_wait(g, timeout_ms, err);
}

bool GraphRegistry::launch_shape(const ShapeGraphKey& key, int timeout_ms, std::string& err) const {
    if (hip_graph_blocked(err)) return false;
    const CapturedGraph* g = (max_shapes_ == 0u || shape_graph_max_shapes(max_shapes_) == 0u)
        ? nullptr
        : find_shape_unchecked(key);
    if (g == nullptr) {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "launch_shape: no graph recorded for n_tok=%d kv=%u gen=%llu spec=%u",
                      key.n_tok,
                      key.kv_bucket,
                      static_cast<unsigned long long>(key.residency_gen),
                      static_cast<unsigned>(key.spec_mode));
        err = buf;
        return false;
    }
    return launch_and_wait(g, timeout_ms, err);
}

bool GraphRegistry::launch_shape_async(const ShapeGraphKey& key, std::string& err) const {
    if (hip_graph_blocked(err)) return false;
    const CapturedGraph* g = (max_shapes_ == 0u || shape_graph_max_shapes(max_shapes_) == 0u)
        ? nullptr
        : find_shape_unchecked(key);
    if (g == nullptr) {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "launch_shape_async: no graph recorded for n_tok=%d kv=%u gen=%llu spec=%u",
                      key.n_tok,
                      key.kv_bucket,
                      static_cast<unsigned long long>(key.residency_gen),
                      static_cast<unsigned>(key.spec_mode));
        err = buf;
        return false;
    }
    return g->launch_async_unchecked(stream_, err);
}

bool GraphRegistry::any_in_flight() const noexcept {
    for (const auto& kv : graphs_) {
        if (kv.second.graph.in_flight()) return true;
    }
    return false;
}

void GraphRegistry::sync_before_destroy() const {
    if (stream_ != nullptr && any_in_flight()) {
        (void) cudaStreamSynchronize((cudaStream_t) stream_);
        for (const auto& kv : graphs_) {
            kv.second.graph.clear_in_flight();
        }
    }
}

void GraphRegistry::evict_to_fit(size_t max_entries, uint64_t max_vram_bytes) {
    if (lru_order_.empty()) return;
    if (graphs_.size() <= max_entries && current_vram_bytes_ <= max_vram_bytes) return;
    sync_before_destroy();
    clear_mru();
    while (!lru_order_.empty() &&
           (graphs_.size() > max_entries || current_vram_bytes_ > max_vram_bytes)) {
        const ShapeGraphKey victim_key = lru_order_.back();
        lru_order_.pop_back();
        const auto vit = graphs_.find(victim_key);
        if (vit != graphs_.end()) {
            current_vram_bytes_ = (current_vram_bytes_ >= vit->second.est_vram_bytes)
                ? (current_vram_bytes_ - vit->second.est_vram_bytes)
                : 0u;
            graphs_.erase(vit);
            ++evictions_;
        }
    }
}

void GraphRegistry::set_max_shapes(size_t max_shapes) {
    max_shapes_ = max_shapes;
    evict_to_fit(max_shapes_, vram_budget_bytes_);
}

void GraphRegistry::set_vram_budget_bytes(uint64_t bytes) {
    vram_budget_bytes_ = bytes;
    evict_to_fit(max_shapes_, vram_budget_bytes_);
}

void GraphRegistry::invalidate_all() {
    if (graphs_.empty()) return;
    sync_before_destroy();
    clear_mru();
    invalidations_ += graphs_.size();
    graphs_.clear();
    lru_order_.clear();
    current_vram_bytes_ = 0u;
}

template <typename Pred>
size_t GraphRegistry::invalidate_matching(Pred&& pred) {
    size_t removed = 0u;
    bool synced = false;
    for (auto it = graphs_.begin(); it != graphs_.end();) {
        if (pred(it->first)) {
            if (!synced) {
                sync_before_destroy();
                synced = true;
            }
            clear_mru();
            current_vram_bytes_ = (current_vram_bytes_ >= it->second.est_vram_bytes)
                ? (current_vram_bytes_ - it->second.est_vram_bytes)
                : 0u;
            lru_order_.erase(it->second.lru_it);
            it = graphs_.erase(it);
            ++removed;
            ++invalidations_;
        } else {
            ++it;
        }
    }
    return removed;
}

size_t GraphRegistry::invalidate_residency_gen(uint64_t current_residency_gen) {
    return invalidate_matching([current_residency_gen](const ShapeGraphKey& k) noexcept {
        return k.residency_gen != current_residency_gen;
    });
}

size_t GraphRegistry::invalidate_kv_grow(uint32_t min_valid_kv_bucket) {
    return invalidate_matching([min_valid_kv_bucket](const ShapeGraphKey& k) noexcept {
        return k.kv_bucket < min_valid_kv_bucket;
    });
}

size_t GraphRegistry::invalidate_kv_grow_or_ptr(uint32_t min_valid_kv_bucket, uint64_t current_ptr_signature) {
    return invalidate_matching([min_valid_kv_bucket, current_ptr_signature](const ShapeGraphKey& k) noexcept {
        return k.kv_bucket < min_valid_kv_bucket || k.ptr_signature != current_ptr_signature;
    });
}

size_t GraphRegistry::invalidate_ptr_signature(uint64_t current_ptr_signature) {
    return invalidate_matching([current_ptr_signature](const ShapeGraphKey& k) noexcept {
        return k.ptr_signature != current_ptr_signature;
    });
}

size_t GraphRegistry::invalidate_lora(uint64_t current_lora_hash) {
    return invalidate_matching([current_lora_hash](const ShapeGraphKey& k) noexcept {
        return k.active_lora_hash != current_lora_hash;
    });
}

}  // namespace strata::core
