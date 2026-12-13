// src/core/graph.cpp - P2.S5: the GraphRegistry implementation.
#include "strata/core/graph.hpp"

#include "strata/platform/cpu_relax.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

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
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#if defined(_WIN32)
    err = "HIP graphs are strictly disabled on Windows 11 ROCm 10 (STRATA_HIP_GRAPH=0)";
    return true;
#else
    const char* v = std::getenv("STRATA_HIP_GRAPH");
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        err = "HIP graph capture/launch is disabled by STRATA_HIP_GRAPH=0";
        return true;
    }
    return false;
#endif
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
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.done_ = nullptr;
        o.nodes_ = 0;
    }
    return *this;
}

void CapturedGraph::reset() {
    // Destroy exec before graph and event; guard every handle for null.
    if (exec_ != nullptr) { cudaGraphExecDestroy(exec_); exec_ = nullptr; }
    if (graph_ != nullptr) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    if (done_ != nullptr) { cudaEventDestroy(done_); done_ = nullptr; }
    nodes_ = 0;
}

bool CapturedGraph::begin(void* stream, std::string& err) {
    if (hip_graph_blocked(err)) return false;
    if (graph_ != nullptr || exec_ != nullptr || done_ != nullptr) {
        err = "begin: this CapturedGraph is already recorded";
        return false;
    }
    const cudaError_t e = cudaStreamBeginCapture((cudaStream_t) stream, cudaStreamCaptureModeThreadLocal);
    return e == cudaSuccess ? true : fail(err, "cudaStreamBeginCapture", e);
}

bool CapturedGraph::end(void* stream, std::string& err) {
    if (hip_graph_blocked(err)) { reset(); return false; }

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
    if (exec_ == nullptr || done_ == nullptr) { err = "launch: not recorded"; return false; }
    cudaError_t e = cudaGraphLaunch(exec_, (cudaStream_t) stream);
    if (e != cudaSuccess) return fail(err, "cudaGraphLaunch", e);
    e = cudaEventRecord(done_, (cudaStream_t) stream);
    return e == cudaSuccess ? true : fail(err, "cudaEventRecord", e);
}

bool CapturedGraph::wait_ms(int timeout_ms) const {
    if (done_ == nullptr) return false;
    const int clamped_ms = timeout_ms < 0 ? 0 : timeout_ms;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(clamped_ms);
    for (;;) {
        const cudaError_t q = cudaEventQuery(done_);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) return false;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        for (int i = 0; i < 64; ++i) strata_cpu_pause();
    }
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    if (hip_graph_blocked(err)) return false;
    if (!body) { err = "record: null capture body"; return false; }
    if (n_tokens <= 0) { err = "record: n_tokens must be positive"; return false; }

    const Key k{(int) type, n_tokens};
    if (graphs_.count(k)) return true;

    CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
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
    if (!g.end(stream_, err)) return false;

    graphs_.emplace(k, std::move(g));
    ++captures_;
    return true;
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    const auto it = graphs_.find(Key{(int) type, n_tokens});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    if (hip_graph_blocked(err)) return false;
    const CapturedGraph* g = find(type, n_tokens);
    if (g == nullptr) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
    return true;
}

}  // namespace strata::core
