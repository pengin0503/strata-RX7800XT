// src/core/session.cpp - one token through all 48 layers.  See the header for why the graphs are per-layer.
#include "strata/core/session.hpp"
#include "strata/core/alesha_v3_loop.hpp"
#include "strata/kernels/alesha_v3_kernels.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/sota_session_hook.hpp"
#include "strata/core/verify_replay.hpp"
#include "strata/spec/controller.hpp"

#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

// The doorbell spin.  x86 pauses, aarch64 yields (include/strata/platform/cpu_relax.hpp).
#include "strata/platform/cpu_relax.hpp"
#define STRATA_SPIN_PAUSE() strata_cpu_pause()

namespace strata::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) {
    if (a <= 1 || n > UINT64_MAX - (a - 1)) return n;
    return (n + a - 1) / a * a;
}

struct EventGuard {
    std::vector<cudaEvent_t> ev;
    explicit EventGuard(size_t n) : ev(n, nullptr) {}
    bool create_all() {
        for (auto& e : ev) {
            if (cudaEventCreate(&e) != cudaSuccess) return false;
        }
        return true;
    }
    ~EventGuard() {
        for (auto e : ev) {
            if (e != nullptr) cudaEventDestroy(e);
        }
    }
};

void destroy_graph_array(cudaGraphExec_t*& arr, int64_t n) {
    if (arr == nullptr) return;
    for (int64_t i = 0; i < n; ++i)
        if (arr[i] != nullptr) cudaGraphExecDestroy(arr[i]);
    delete[] arr;
    arr = nullptr;
}

void clamp_layer_range(const ModelGeometry& g, int64_t& layer_lo, int64_t& layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    if (layer_lo > layer_hi) layer_lo = layer_hi;
}

uint64_t gdn_state_floats(const ModelGeometry& g) {
    const uint64_t conv_hist = g.ssm_d_conv > 1 ? (uint64_t) (g.ssm_d_conv - 1) : 0;
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * conv_hist;
}

// Wave 2 Lane 2: Zero-Bubble Host Runtime & Pipelined Decode Session helpers.
// STRATA_GFX11_ZERO_BUBBLE_PIPE: default ON on gfx1101 via lock-free std::atomic + std::strtol.
inline bool session_is_gfx1101_device() noexcept {
#if defined(STRATA_USE_HIP)
    static std::atomic<int> arch_cache[64]{};  // 0 unknown, 1 gfx1101, 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = arch_cache[dev].load(std::memory_order_acquire);
    if (st == 0) {
        cudaDeviceProp props{};
        const bool ok = cudaGetDeviceProperties(&props, dev) == cudaSuccess &&
                        strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101");
        if (!ok) (void) cudaGetLastError();
        st = ok ? 1 : 2;
        arch_cache[dev].store(st, std::memory_order_release);
    }
    return st == 1;
#else
    return false;
#endif
}

inline bool session_zero_bubble_pipe_enabled() noexcept {
    static std::atomic<int> cached_override{-2};  // -2 uninit, -1 unset, 0 off, 1 on
    int ov = cached_override.load(std::memory_order_acquire);
    if (ov == -2) {
        ov = strata::core::parse_env_tristate_strtol("STRATA_GFX11_ZERO_BUBBLE_PIPE");
        cached_override.store(ov, std::memory_order_release);
    }
    if (ov >= 0) return ov != 0;
    return session_is_gfx1101_device();
}

// Adaptive short-pause backoff: avoids busy-spin power waste without adding wakeup bubbles.
inline void session_adaptive_pause(uint32_t spins) noexcept {
    if (spins < 64u) {
        STRATA_SPIN_PAUSE();
    } else if (spins < 512u) {
        STRATA_SPIN_PAUSE();
        STRATA_SPIN_PAUSE();
        STRATA_SPIN_PAUSE();
        STRATA_SPIN_PAUSE();
    } else if (spins < 2048u) {
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
}

// Asynchronous DeviceVerifyCommitMailbox epoch / event poller replacing blocking full-stream sync.
inline bool session_poll_mailbox_epoch_async(const DeviceVerifyCommitMailbox* h_mailbox,
                                             uint64_t target_epoch,
                                             cudaEvent_t fallback_event,
                                             double timeout_ms,
                                             std::string& err,
                                             const char* tag) {
    using PollClock = std::chrono::steady_clock;
    const auto t0 = PollClock::now();
    uint32_t spins = 0;
    for (;;) {
        if (h_mailbox != nullptr && target_epoch > 0) {
            const uint64_t seen_host =
                *reinterpret_cast<const volatile uint64_t*>(&h_mailbox->host_visible_epoch);
            const uint64_t seen_dev =
                *reinterpret_cast<const volatile uint64_t*>(&h_mailbox->epoch);
            if (seen_host >= target_epoch || seen_dev >= target_epoch) {
                strata_load_fence();
                return true;
            }
        }
        if (fallback_event != nullptr && (h_mailbox == nullptr || target_epoch == 0 || (spins & 15u) == 15u)) {
            const cudaError_t q = cudaEventQuery(fallback_event);
            if (q == cudaSuccess) {
                strata_load_fence();
                return true;
            }
            if (q != cudaErrorNotReady) {
                err = std::string(tag) + ": " + cudaGetErrorString(q);
                return false;
            }
        }
        if ((spins & 255u) == 255u) {
            const double elapsed =
                std::chrono::duration<double, std::milli>(PollClock::now() - t0).count();
            if (elapsed > timeout_ms) {
                err = std::string(tag) + ": async mailbox/event poll timed out";
                return false;
            }
        }
        session_adaptive_pause(spins++);
    }
}

// Per-session SpecDepthCostController registry fed by live accepted_tokens and round_ms.
class SessionSpecDepthRegistry {
public:
    void reset(const SessionState* owner, int max_spec) {
        if (owner == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        strata::spec::SpecDepthCostController::Config cfg{};
        cfg.max_spec = std::clamp(max_spec, 1, strata::spec::SpecDepthCostController::kMaxSpec);
        auto& entry = entries_[owner];
        entry.ctrl = strata::spec::SpecDepthCostController(cfg);
        entry.last_k = entry.ctrl.current_k();
    }

    int observe_and_choose(const SessionState* owner, int proposed_k, int accepted_tokens,
                           double round_ms, int max_spec) {
        const int cap = std::clamp(max_spec, 1, strata::spec::SpecDepthCostController::kMaxSpec);
        if (owner == nullptr) return cap;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(owner);
        if (it == entries_.end()) {
            strata::spec::SpecDepthCostController::Config cfg{};
            cfg.max_spec = cap;
            it = entries_.emplace(owner, Entry{strata::spec::SpecDepthCostController(cfg), cap}).first;
        }
        strata::spec::SpecDepthCostController::Observation obs{};
        obs.proposed_k = std::clamp(proposed_k, 1, cap);
        obs.accepted_tokens = std::clamp(accepted_tokens, 0, obs.proposed_k);
        obs.round_ms = round_ms;
        it->second.ctrl.observe(obs);
        const auto dec = it->second.ctrl.choose_depth(cap);
        it->second.last_k = dec.k;
        return dec.k;
    }

    void erase(const SessionState* owner) {
        if (owner == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        entries_.erase(owner);
    }

private:
    struct Entry {
        strata::spec::SpecDepthCostController ctrl{};
        int last_k = 1;
    };
    std::mutex mu_;
    std::map<const SessionState*, Entry> entries_;
};

inline SessionSpecDepthRegistry& session_spec_depth_registry() {
    static SessionSpecDepthRegistry reg;
    return reg;
}

bool poll_doorbell(const Doorbell* db, cudaEvent_t probe, uint32_t want, int64_t layer,
                   const char* tag, std::string& err, bool* mid_graph_out) {
    bool rang = false;
    bool mid_graph = false;
    const bool zero_bubble_on = session_zero_bubble_pipe_enabled();
    volatile uint32_t* const seq = db->h_seq;
    uint32_t spins = 0;
    for (;;) {
        // Per-iteration driver query is required so mapped pinned doorbell writes become host-visible.
        const cudaError_t q = cudaEventQuery(probe);
        if (!rang && *seq >= want) {
            rang = true;
            mid_graph = (q != cudaSuccess);
        }
        if (q == cudaSuccess) break;
        if (q != cudaErrorNotReady) {
            err = std::string(tag) + "query at layer " + std::to_string(layer) + ": " + cudaGetErrorString(q);
            return false;
        }
        if (rang) break;
        if (zero_bubble_on) session_adaptive_pause(spins++);
        else STRATA_SPIN_PAUSE();
    }
    strata_load_fence();
    if (mid_graph_out != nullptr) *mid_graph_out = mid_graph;
    if (!rang) {
        err = std::string(tag) + "layer " + std::to_string(layer) + " ended without ringing";
        return false;
    }
    return true;
}

bool finish_layer_post(SessionState& s, SessionGraphs& gr, int64_t l, int64_t k, int64_t n_embd,
                       size_t parts_bytes, float* y_miss, PoolFn pool, HitFn hits, void* user,
                       cudaStream_t cs, const char* tag, std::string& err) {
    if (hits != nullptr) hits(user, cs, HitPhase::Launch, s.db->h_ids, k);
    if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, n_embd, k, y_miss);
    const cudaError_t me = cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);
    if (me != cudaSuccess) {
        err = std::string(tag) + "copy parts[" + std::to_string(l) + "]: " + cudaGetErrorString(me);
        return false;
    }
    if (hits != nullptr) hits(user, cs, HitPhase::Combine, nullptr, 0);
    const cudaError_t pe = cudaGraphLaunch(gr.posts[l], cs);
    if (pe != cudaSuccess) {
        err = std::string(tag) + "launch post[" + std::to_string(l) + "]: " + cudaGetErrorString(pe);
        return false;
    }
    return true;
}

}  // namespace

/// `NG_HIST` rows of `hc_dim` floats: the PLE conv's history, which is the ONLY PLE state that lives in the
/// session arena.  The table and the weights are model-level and the caller owns them.
static uint64_t ple_hist_bytes() {
    return (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi) {
    clamp_layer_range(g, layer_lo, layer_hi);
    // QSA layers are `l % interval == interval-1`, so exactly `bound / interval` of them live below `bound`
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += gdn_buffers_bytes(g);
    n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    // One QSA state carries the RoPE table; the others borrow it (P7: 64 MiB per layer at 262K).
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, true) + (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();                       // the PLE's NG_HIST normalized history rows
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi) {
    clamp_layer_range(g, layer_lo, layer_hi);
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.qsa_ord0 = layer_lo / I;
    if (g.n_qsa_layers() > 0 && s.qsa_ord0 >= g.n_qsa_layers()) s.qsa_ord0 = g.n_qsa_layers() - 1;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    // the QSA states are separate allocations carved from one arena, because `QsaState` is a struct of
    // pointers and `qsa_state_init` writes them - a contiguous array would need the arena to be laid out the
    // same way, which is a coupling with nothing to gain.  Only the range's ordinals are initialized; the
    // rest stay value-initialized nulls.  The FIRST ALLOCATED one (the session's primary, ordinal qsa_ord0)
    // owns the RoPE table that the others - and the prefill staging identity, and the MTP drafter - borrow.
    const uint64_t first = qsa_state_bytes(g, max_cells, true), rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? first + (uint64_t) (s.qsa_alloc - 1) * rest : 0);
    s.qsa_states = g.n_qsa_layers() > 0 ? new QsaState[(size_t) g.n_qsa_layers()]() : nullptr;
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    // a layer whose pinned RAM could not be had (KV streaming's host copy) is half-built: going on would have the
    // attention read null host pointers at the first request ("illegal memory access"), so the session fails here
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_init(g, max_cells, qp + (j == 0 ? 0 : first + (uint64_t) (j - 1) * rest),
                           s.qsa_states[s.qsa_ord0 + j], j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0]) == 0) {
            session_release(s);
            delete[] s.qsa_states;
            s.qsa_states = nullptr;
            return 0;
        }
    qsa_buffers_init(g, max_cells, s.qsa_buf_arena, s.qsa_bufs);

    s.moe_arena = take(moe_buffers_bytes(g, k));
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    s.block_arena = take(block_buffers_bytes(g));
    block_buffers_init(g, s.block_arena, s.block);
    // THE PLE HISTORY: NG_HIST rows of hc_dim floats, row-fastest.  Sequence state, carved here and zeroed by
    // `session_zero`; it survives every token, which is the whole point of a conv history.
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.R = s.block.R;
    session_spec_depth_registry().reset(&s, strata::spec::SpecDepthCostController::Config{}.max_spec);
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    strata::core::sota_session_emit_startup_banner_if_active("session");
#endif
    return used;
}

void session_release(SessionState& s) {
    session_spec_depth_registry().erase(&s);
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        if (q.owns_rope) {
            strata::kernels::rope_table_release(q.cos_tab);
            q.owns_rope = false;
        }
    }
}

#if defined(STRATA_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
void window_reset(const strata::core::SessionState* ss);   // metal/src/engine/window.cpp: that session's running state (the main one or a batch slot's) back to a new sequence's
}  // namespace strata::metal_engine
namespace strata::core {
#endif

void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) {
#if defined(STRATA_GPU_METAL)
    // the running state lives in the Metal decode window; the session's own device buffers are not read there
    (void) g; (void) R_init; (void) stream;
    strata::metal_engine::window_reset(&s);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    return;
#endif
    cudaStream_t cs = (cudaStream_t) stream;
    // the residual: `hc` copies of the one vector a caller hands in.  A real sequence's first token is the
    // embedding broadcast to every stream, which is the reference's own initial condition.
    if (R_init != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            cudaMemcpyAsync(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4,
                            cudaMemcpyDeviceToDevice, cs);
    } else {
        cudaMemsetAsync(s.block.R, 0, (size_t) g.hc * g.n_embd * 4, cs);
    }
    // every owned GDN layer's recurrence and conv history
    if (s.gdn_alloc > 0)
        cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    // and every owned QSA layer's cache and indexer
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    session_spec_depth_registry().reset(&s, strata::spec::SpecDepthCostController::Config{}.max_spec);
}

/// Sets `s.gdn.state`/`conv_state` for `layer`, which is what makes one layer's GDN state its own.  Shared by
/// the direct and captured paths so the two cannot disagree about which slice a layer owns.
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) {
    if (is_qsa_layer(g, layer)) return;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t gdn_index = layer - layer / I;
    s.gdn.state = s.gdn_state + (size_t) (gdn_index - s.gdn_ord0) * gdn_state_floats(g);
    s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
}

/// The per-token staging every QSA layer's captured H2D reads FROM.  Must run before each replay: the graphs
/// captured the SOURCE POINTER, not the value, and that is exactly why the buffers are pinned and fixed.
void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) {
    if (s.qsa_alloc <= 0) return;
    const strata::kernels::QsaShapes sh = qsa_shapes(g);
    const int32_t p = (int32_t) (pos_base + pos);
    const size_t n_head = (size_t) g.n_head;
    QsaState& q0 = s.qsa_states[s.qsa_ord0];
    qsa_step_fill(q0.host_step, pos, sh);
    std::fill_n(q0.host_pos, n_head, p);
    const strata::kernels::QsaTokenLayout token(g.n_head);
    for (int64_t j = 1; j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        std::memcpy(q.host_pos, q0.host_pos, token.words * sizeof(int32_t));
    }
}

bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split, int64_t layer_lo, int64_t layer_hi) {
    if (gr.captured) return true;
    clamp_layer_range(g, layer_lo, layer_hi);
    gr.execs = new cudaGraphExec_t[(size_t) g.n_layers]();
    gr.posts = new cudaGraphExec_t[(size_t) g.n_layers]();
    if (split) {
        gr.preA = new cudaGraphExec_t[(size_t) g.n_layers]();
        gr.preB = new cudaGraphExec_t[(size_t) g.n_layers]();
        for (int k = 0; k < 5; ++k) gr.preP[k] = new cudaGraphExec_t[(size_t) g.n_layers]();
    }
    gr.split_captured = split;
    gr.n = 0;
    auto cleanup_capture = [&]() {
        destroy_graph_array(gr.execs, g.n_layers);
        destroy_graph_array(gr.posts, g.n_layers);
        destroy_graph_array(gr.preA, g.n_layers);
        destroy_graph_array(gr.preB, g.n_layers);
        for (int k = 0; k < 5; ++k) destroy_graph_array(gr.preP[k], g.n_layers);
        gr.split_captured = false;
        gr.parts_dev = nullptr;
        gr.n = 0;
        gr.captured = false;
    };

    // Reuse one non-blocking capture stream across all layers (avoids 2*L..9*L stream/HSA queue churn).
    struct CaptureStreamGuard {
        cudaStream_t s = nullptr;
        ~CaptureStreamGuard() { if (s != nullptr) cudaStreamDestroy(s); }
    } cap_stream;
    if (layer_lo < layer_hi && cudaStreamCreateWithFlags(&cap_stream.s, cudaStreamNonBlocking) != cudaSuccess) {
        cleanup_capture();
        err = "session_capture: stream create failed";
        return false;
    }

    int64_t qsa_index = s.qsa_ord0;
    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        QsaState& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[s.qsa_primary()];

        // **TWO GRAPHS PER LAYER, SPLIT AT THE ROUTER.**  `pre` ends with the doorbell rung; the host then runs
        // the CPU pool on what it published; `post` combines those experts with THIS layer's weights.  Capturing
        // them together is what the old single graph could not do, and the reason it could not is that
        // `moe_combine` needs the pool's answer and the pool needs the router's.
        auto capture = [&](bool post, cudaGraphExec_t* out, const char* what, int half = 0,
                           int stage_prefix = 0) -> bool {
            cudaStream_t cs = cap_stream.s;
            if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                err = "session_capture: begin failed at layer " + std::to_string(l);
                return false;
            }
            err.clear();
            // R0.9: `half` is 0 for every mode except the split capture, where it selects a prefix of the
            // stages so the mixer and the FFN-front-plus-router can be timed separately.
            const bool ok = post
                                ? block_layer_post(tables, g, l, s.k, s.moe, s.block, parts, (void*) cs, err)
                                : block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                                                  s.block, (void*) cs, err, s.db, s.ple.ready() ? &s.ple : nullptr,
                                                  half, stage_prefix);
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
            if (!ok) {
                if (graph != nullptr) cudaGraphDestroy(graph);
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " + err;
                return false;
            }
            if (ce != cudaSuccess) {
                if (graph != nullptr) cudaGraphDestroy(graph);
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " +
                      cudaGetErrorString(ce) + " (a synchronous call in the layer?)";
                return false;
            }
            const cudaError_t ie = cudaGraphInstantiate(out, graph, 0);
            cudaGraphDestroy(graph);
            if (ie != cudaSuccess) {
                err = "session_capture: instantiate failed at layer " + std::to_string(l);
                return false;
            }
            return true;
        };
        if (!capture(/*post=*/false, &gr.execs[l], "pre")) { cleanup_capture(); return false; }
        if (!capture(/*post=*/true, &gr.posts[l], "post")) { cleanup_capture(); return false; }
        if (split) {
            if (!capture(/*post=*/false, &gr.preA[l], "preA", /*half=*/1)) { cleanup_capture(); return false; }
            if (!capture(/*post=*/false, &gr.preB[l], "preB", /*half=*/2)) { cleanup_capture(); return false; }
            // Prefixes 1..5, ALL through the new parameter - including the fifth, so that it and the fourth
            // differ only in the one stage between them and not in how many nodes their graphs carry.
            for (int k = 1; k <= 5; ++k)
                if (!capture(/*post=*/false, &gr.preP[k - 1][l], "preP", /*half=*/0, /*stage_prefix=*/k)) {
                    cleanup_capture();
                    return false;
                }
        }
        ++gr.n;
        if (qsa) ++qsa_index;
    }
    gr.captured = true;
    gr.parts_dev = const_cast<float*>(parts);   // the address the graphs baked in; the loop copies here
    return true;
}

bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                    void* stream, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_replay: not captured"; return false; }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const cudaError_t e = cudaGraphLaunch(gr.execs[l], cs);
        if (e != cudaSuccess) {
            err = "session_replay: layer " + std::to_string(l) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                         SessionGraphs& gr, void* stream, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers || gr.posts == nullptr) {
        err = "session_replay_full: not captured with post graphs";
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        // `pre[l]` then `post[l]`, in the order `session_loop` uses.  The two are ordered on one stream, and
        // `post[l]` reads what `pre[l]` wrote, so they cannot be reordered or run concurrently.
        cudaError_t e = cudaGraphLaunch(gr.execs[l], cs);
        if (e != cudaSuccess) {
            err = "session_replay_full: pre[" + std::to_string(l) + "]: " + cudaGetErrorString(e);
            return false;
        }
        e = cudaGraphLaunch(gr.posts[l], cs);
        if (e != cudaSuccess) {
            err = "session_replay_full: post[" + std::to_string(l) + "]: " + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

void session_graphs_free(SessionGraphs& gr) {
    destroy_graph_array(gr.execs, gr.n);
    destroy_graph_array(gr.posts, gr.n);
    destroy_graph_array(gr.preA, gr.n);
    destroy_graph_array(gr.preB, gr.n);
    for (int k = 0; k < 5; ++k) destroy_graph_array(gr.preP[k], gr.n);
    gr.split_captured = false;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.captured = false;
}

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string& err) {
    if (y_miss != nullptr || probe != nullptr) {
        err = "SessionLoopScratch::init: already initialised";
        return false;
    }
    parts_bytes = parts_bytes_in;
    // MAPPED as well as pinned: the token graph's handoff kernel reads it through its device pointer.
    if (strata::core::host_alloc_guarded((void**) &y_miss, parts_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = "SessionLoopScratch: cudaHostAlloc for the pool's staging failed";
        return false;
    }
    std::memset(y_miss, 0, parts_bytes);
    if (cudaEventCreateWithFlags(&probe, cudaEventDisableTiming) != cudaSuccess) {
        err = "SessionLoopScratch: cudaEventCreateWithFlags failed";
        free();
        return false;
    }
    // **PIN THE HOST ONCE, NOT ONCE PER TOKEN.**  `ExpertPool` builds its workers from `physical_cores(true)`,
    // which drops the first physical core so the host loop can spin without taking a worker's cycles - and
    // nothing in the pool can pin the host, so if this does not happen the spin is free to land on a worker's
    // core or its SMT sibling.  The symptom is not an error: it is a CPU path at 26.9 GB/s where the same pool
    // runs at 36.32.  It was being done and undone on EVERY token, which is a syscall pair on the critical path
    // for a property that wants to hold for the whole session.
    // The host's core is the pool's reserved one: the first physical core, or the last with --host-core last (F12),
    // or the first core's SMT sibling with --host-core sibling.
    const int host_core = strata::kernels::cpu::planned_host_core();
    if (host_core >= 0) {
        pinned_core = strata::kernels::cpu::pin_current_thread(host_core);
        pinned = pinned_core.valid;
    } else {
        const std::vector<int> cores = strata::kernels::cpu::physical_cores(false);
        if (!cores.empty()) {
            pinned_core = strata::kernels::cpu::pin_current_thread(cores[0]);
            pinned = pinned_core.valid;
        }
    }
    strata::platform::name_this_thread("strata-host");
    strata::aux_cpus::note_owned_thread();   // the host: --aux-cpus leaves it where it is
    return true;
}

void SessionLoopScratch::free() {
    // Restores the caller's affinity on every path, including teardown: a library that silently leaves its
    // caller's thread nailed to one core is worse than one that never pinned at all.
    if (pinned) {
        strata::kernels::cpu::restore_thread_affinity(pinned_core);
        pinned = false;
        pinned_core = {};
    }
    if (probe != nullptr) { cudaEventDestroy(probe); probe = nullptr; }
    if (y_miss != nullptr) { cudaFreeHost(y_miss); y_miss = nullptr; }
    parts_bytes = 0;
}

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  PoolFn pool, HitFn hits, void* user, bool overlap, void* stream, std::string& err,
                  float* dump_layers, SessionLoopScratch* scratch) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_loop: not captured"; return false; }
    if (gr.parts_dev == nullptr) { err = "session_loop: the graphs were captured without a parts buffer"; return false; }
    if (s.db == nullptr) { err = "session_loop: no doorbell; the loop has nothing to poll"; return false; }

    cudaStream_t cs = (cudaStream_t) stream;
    const int64_t k = s.k;
    const size_t parts_bytes = (size_t) k * g.n_embd * 4;
    ++gr.calls_total;

    // Stage per-token QSA positions into pinned host buffers read by captured H2D nodes.
    stage_token(g, pos, pos_base, s);

    // Zero-allocation token path when caller supplies a session-owned scratch; fall back to local RAII scratch.
    SessionLoopScratch local;
    if (scratch == nullptr) {
        if (!local.init(parts_bytes, err)) return false;
        scratch = &local;
    }
    struct LocalFree { SessionLoopScratch* p; ~LocalFree() { if (p != nullptr) p->free(); } }
        local_free{scratch == &local ? &local : nullptr};
    if (scratch->parts_bytes != parts_bytes) {
        err = "session_loop: the scratch was sized for a different k or n_embd";
        return false;
    }

    float* y_miss = scratch->y_miss;
    cudaEvent_t probe = scratch->probe;

    if (const cudaError_t ze = cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);
        ze != cudaSuccess) {
        err = "session_loop: initial parts copy: " + std::string(cudaGetErrorString(ze));
        return false;
    }
    doorbell_reset(*s.db);
    uint32_t expected = 0;

    auto launch_pre = [&](int64_t l, const char* tag, std::string& lerr) -> bool {
        const cudaError_t le = cudaGraphLaunch(gr.execs[l], cs);
        if (le != cudaSuccess) {
            lerr = std::string(tag) + "launch pre[" + std::to_string(l) + "]: " + cudaGetErrorString(le);
            return false;
        }
        const cudaError_t re = cudaEventRecord(probe, cs);
        if (re != cudaSuccess) {
            lerr = std::string(tag) + "event record[" + std::to_string(l) + "]: " + cudaGetErrorString(re);
            return false;
        }
        return true;
    };

    // Optional alesha-v3 recurrent-depth loop path (default OFF; stock path below unchanged when inactive).
    if (s.alesha_loop != nullptr && s.alesha_loop->is_active()) {
        if (g.n_layers != strata::loop::alesha_v3::kNumLayers ||
            g.hc != strata::loop::alesha_v3::kNumStreams ||
            g.n_embd != strata::loop::alesha_v3::kHiddenDim) {
            err = "session_loop: alesha-v3 requires Qwen4-35B-A3B geometry (n_layers=40, hc=4, n_embd=2048)";
            return false;
        }
        constexpr const char* kAleshaTag = "session_loop: alesha-v3 ";
        const size_t r_bytes = static_cast<size_t>(strata::loop::alesha_v3::kStateDim) * sizeof(float);
        auto run_gpu_layer = [&](int l, std::string& lerr) -> bool {
            return launch_pre(l, kAleshaTag, lerr) &&
                   poll_doorbell(s.db, probe, ++expected, l, kAleshaTag, lerr, nullptr) &&
                   finish_layer_post(s, gr, l, k, g.n_embd, parts_bytes, y_miss, pool, hits, user, cs, kAleshaTag, lerr);
        };
        if (s.alesha_gpu != nullptr && s.alesha_gpu->base != nullptr) {
            const int T = s.alesha_loop->passes();
            const auto& cfg = s.alesha_loop->adapter().config();
            for (int l = 0; l < strata::loop::alesha_v3::kCoreStartLayer; ++l)
                if (!run_gpu_layer(l, err)) return false;
            if (cudaMemcpyAsync(s.alesha_gpu->a_prelude, s.R, r_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "session_loop: alesha-v3 prelude D2D failed";
                return false;
            }
            for (int pass = 0; pass < T; ++pass) {
                if (pass >= 1 && !strata::kernels::alesha_v3_gpu_workspace_entry(
                        *s.alesha_gpu, cfg, s.alesha_gpu->s_prev, s.alesha_gpu->a_prelude, pass, T, s.R, cs, err))
                    return false;
                for (int l = strata::loop::alesha_v3::kCoreStartLayer; l < strata::loop::alesha_v3::kCoreEndLayer; ++l) {
                    if (!run_gpu_layer(l, err)) return false;
                    if (pass >= 1) {
                        const int m_idx = strata::loop::alesha_v3::mixer_index_for_layer(l);
                        if (m_idx >= 0 && !strata::kernels::alesha_v3_gpu_cross_pass_mixer(
                                *s.alesha_gpu, cfg, m_idx, s.R, s.alesha_gpu->s_prev, pass, T, s.R, cs, err))
                            return false;
                    }
                }
                if (cudaMemcpyAsync(s.alesha_gpu->s_prev, s.R, r_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "session_loop: alesha-v3 s_prev D2D failed";
                    return false;
                }
            }
            for (int l = strata::loop::alesha_v3::kCoreEndLayer; l < strata::loop::alesha_v3::kNumLayers; ++l)
                if (!run_gpu_layer(l, err)) return false;
            if (cudaStreamSynchronize(cs) != cudaSuccess) { err = "session_loop: alesha-v3 GPU final sync"; return false; }
            return true;
        }
        thread_local std::vector<float> h_R;
        h_R.resize(strata::loop::alesha_v3::kStateDim);
        if (cudaMemcpyAsync(h_R.data(), s.R, r_bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "session_loop: alesha-v3 initial R D2H failed";
            return false;
        }
        auto run_single_layer = [&](int l, int /*pass_idx*/, int /*state_slot*/, float* R_host, std::string& lerr) -> bool {
            if (cudaMemcpyAsync(s.R, R_host, r_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                lerr = "session_loop: alesha-v3 R H2D failed at layer " + std::to_string(l);
                return false;
            }
            if (!run_gpu_layer(l, lerr)) return false;
            if (cudaMemcpyAsync(R_host, s.R, r_bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                lerr = "session_loop: alesha-v3 R D2H failed after layer " + std::to_string(l);
                return false;
            }
            return true;
        };
        if (!s.alesha_loop->execute_40_layers(h_R.data(), run_single_layer, err)) return false;
        if (cudaMemcpyAsync(s.R, h_R.data(), r_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "session_loop: alesha-v3 final R H2D failed";
            return false;
        }
        return true;
    }

    if (dump_layers != nullptr) {
        const size_t n = (size_t) g.hc * (size_t) g.n_embd;
        const cudaError_t de = cudaMemcpyAsync(dump_layers, s.R, n * sizeof(float), cudaMemcpyDeviceToHost, cs);
        if (de != cudaSuccess) {
            err = "session_loop: dump the input residual: " + std::string(cudaGetErrorString(de));
            return false;
        }
    }
    constexpr const char* kLoopTag = "session_loop: ";
    if (!launch_pre(0, kLoopTag, err)) return false;

    const bool zero_bubble_on = session_zero_bubble_pipe_enabled();
    const auto t_round_start = std::chrono::steady_clock::now();
    auto t_launch = t_round_start;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        bool mid_graph = false;
        if (!poll_doorbell(s.db, probe, ++expected, l, kLoopTag, err, &mid_graph)) return false;
        if (mid_graph) ++gr.rings_mid_graph;
        const auto t_ring = std::chrono::steady_clock::now();
        gr.ms_to_ring += std::chrono::duration<double, std::milli>(t_ring - t_launch).count();

        if (!finish_layer_post(s, gr, l, k, g.n_embd, parts_bytes, y_miss, pool, hits, user, cs, kLoopTag, err))
            return false;

        if (dump_layers != nullptr) {
            const size_t n = (size_t) g.hc * (size_t) g.n_embd;
            const cudaError_t de = cudaMemcpyAsync(dump_layers + (size_t) (l + 1) * n, s.R, n * sizeof(float),
                                                   cudaMemcpyDeviceToHost, cs);
            if (de != cudaSuccess) {
                err = "session_loop: dump layer " + std::to_string(l) + ": " + cudaGetErrorString(de);
                return false;
            }
        }
        if (!overlap && cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "session_loop: sync at layer " + std::to_string(l);
            return false;
        }
        if (l + 1 < g.n_layers && !launch_pre(l + 1, kLoopTag, err)) return false;
        const auto t_end = std::chrono::steady_clock::now();
        gr.ms_host += std::chrono::duration<double, std::milli>(t_end - t_ring).count();
        t_launch = t_end;
    }
    if (!overlap || dump_layers != nullptr) {
        if (zero_bubble_on) {
            if (cudaEventRecord(probe, cs) != cudaSuccess) {
                err = "session_loop: final event record";
                return false;
            }
            if (!session_poll_mailbox_epoch_async(nullptr, 0, probe, 20000.0, err, "session_loop: final async wait")) {
                return false;
            }
        } else if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "session_loop: final sync";
            return false;
        }
    }
    const double round_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_round_start).count();
    (void) session_spec_depth_registry().observe_and_choose(
        &s, 1, 1, round_ms, strata::spec::SpecDepthCostController::Config{}.max_spec);
    return true;
}

bool session_token(const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base,
                   SessionState& s, const float* parts, void* stream, bool sync_every_layer,
                   std::string& err) {
    cudaStream_t cs = (cudaStream_t) stream;
    int64_t qsa_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        QsaState& qst = qsa ? s.qsa_states[qsa_index++] : s.qsa_states[s.qsa_primary()];
        err.clear();
        if (!block_layer(tables, g, l, pos, pos_base, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                         s.block, parts, stream, err, nullptr, s.ple.ready() ? &s.ple : nullptr)) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }

        if (sync_every_layer) {
            // THE DEBUG MODE, and its cost is the point: it is a real synchronisation after every layer, which
            // P2.X3 forbids in the fast path.  It exists to turn an ASYNCHRONOUS error - a kernel reading a
            // buffer a later layer wrote, or an out-of-range launch - into a failure AT THE LAYER THAT CAUSED
            // IT, instead of a wrong number 40 layers later or at the end of the token.
            const cudaError_t e = cudaStreamSynchronize(cs);
            if (e != cudaSuccess) {
                err = "layer " + std::to_string(l) + ": " + cudaGetErrorString(e);
                return false;
            }
        }
    }
    return true;
}


#include "session_token_graph.inl"

}  // namespace strata::core
