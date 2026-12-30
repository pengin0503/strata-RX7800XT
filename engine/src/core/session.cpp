// src/core/session.cpp - one token through all 48 layers.  See the header for why the graphs are per-layer.
#include "strata/core/session.hpp"
#include "strata/core/alesha_v3_loop.hpp"
#include "strata/kernels/alesha_v3_kernels.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/sota_session_hook.hpp"
#include "kv_disk_backing.hpp"
#include "kv_disk_options.hpp"
#include "../spec/strata_0236_spec_policy.hpp"
#include "../spec/swift_spec_unified_dispatch.hpp"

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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <limits>
#include <vector>

// The doorbell spin.  x86 pauses, aarch64 yields (include/strata/platform/cpu_relax.hpp).
#include "strata/platform/cpu_relax.hpp"
#include "strata/platform/host_helpers.hpp"
#define STRATA_SPIN_PAUSE() strata_cpu_pause()

namespace strata::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) {
    if (a <= 1 || n > UINT64_MAX - (a - 1)) return n;
    return (n + a - 1) / a * a;
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

// Dynamic std::getenv boolean parser (never static-const cached, never raw atoi(getenv)).
inline bool session_env_flag_enabled(const char* name) noexcept {
    return ::strata::platform::env_bool(name, false);
}

// Stack-buffered integer append and in-place error builders: zero temporary std::string / std::to_string churn.
inline void session_append_i64(std::string& out, int64_t v) {
    char buf[32];
    char* ptr = buf + sizeof(buf);
    uint64_t u = (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    do {
        *--ptr = static_cast<char>('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    if (v < 0) *--ptr = '-';
    out.append(ptr, static_cast<size_t>((buf + sizeof(buf)) - ptr));
}

inline void session_set_err_cuda(std::string& err, const char* prefix, cudaError_t e) {
    err.assign(prefix);
    err.append(cudaGetErrorString(e));
}

inline void session_set_err_layer(std::string& err, const char* tag, const char* mid, int64_t layer,
                                  const char* suffix) {
    err.assign(tag);
    err.append(mid);
    session_append_i64(err, layer);
    if (suffix != nullptr && suffix[0] != '\0') err.append(suffix);
}

inline void session_set_err_layer_cuda(std::string& err, const char* tag, const char* mid, int64_t layer,
                                       const char* after_layer, cudaError_t e) {
    err.assign(tag);
    err.append(mid);
    session_append_i64(err, layer);
    if (after_layer != nullptr && after_layer[0] != '\0') err.append(after_layer);
    err.append(cudaGetErrorString(e));
}

inline void session_prepend_layer_err(std::string& err, int64_t layer) {
    char buf[48];
    char* end = buf + sizeof(buf);
    char* ptr = end;
    *--ptr = ' ';
    *--ptr = ':';
    uint64_t u = (layer < 0) ? (0ULL - static_cast<uint64_t>(layer)) : static_cast<uint64_t>(layer);
    do {
        *--ptr = static_cast<char>('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    if (layer < 0) *--ptr = '-';
    static constexpr char kPrefix[] = "layer ";
    constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
    ptr -= kPrefixLen;
    std::memcpy(ptr, kPrefix, kPrefixLen);
    err.insert(0u, ptr, static_cast<size_t>(end - ptr));
}

// Reusable event-handle storage: borrows a thread_local pre-reserved vector (with re-entrancy fallback)
// so repeated replay/profiling calls avoid per-call std::vector heap allocations.
struct EventGuard {
    struct TlsPool {
        std::vector<cudaEvent_t> buf;
        bool in_use = false;
    };
    static TlsPool& tls_pool() noexcept {
        thread_local TlsPool pool;
        return pool;
    }
    static std::vector<cudaEvent_t>& select_buf(std::vector<cudaEvent_t>& fallback, bool& borrowed) noexcept {
        TlsPool& pool = tls_pool();
        if (!pool.in_use) {
            pool.in_use = true;
            borrowed = true;
            return pool.buf;
        }
        borrowed = false;
        return fallback;
    }

    std::vector<cudaEvent_t> local_ev;
    bool using_tls = false;
    std::vector<cudaEvent_t>& ev;

    explicit EventGuard(size_t n) : ev(select_buf(local_ev, using_tls)) {
        ev.assign(n, nullptr);
    }
    bool create_all() {
        for (auto& e : ev) {
            if (cudaEventCreate(&e) != cudaSuccess) return false;
        }
        return true;
    }
    ~EventGuard() {
        for (auto& e : ev) {
            if (e != nullptr) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        ev.clear();
        if (using_tls) tls_pool().in_use = false;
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

inline uint64_t gdn_conv_offset_floats(const ModelGeometry& g) noexcept {
    if (g.ssm_state_size <= 0 || g.ssm_v_heads <= 0) return 0;
    return static_cast<uint64_t>(g.ssm_state_size) *
           static_cast<uint64_t>(g.ssm_v_heads) *
           static_cast<uint64_t>(g.ssm_state_size);
}

inline uint64_t gdn_state_floats(const ModelGeometry& g) noexcept {
    const uint64_t conv_hist = g.ssm_d_conv > 1 ? static_cast<uint64_t>(g.ssm_d_conv - 1) : 0;
    const uint64_t conv_ch = g.ssm_conv_channels > 0 ? static_cast<uint64_t>(g.ssm_conv_channels) : 0;
    return gdn_conv_offset_floats(g) + conv_ch * conv_hist;
}

bool poll_doorbell(const Doorbell* db, cudaEvent_t probe, uint32_t want, int64_t layer,
                   const char* tag, std::string& err, bool* mid_graph_out) {
    bool rang = false;
    bool mid_graph = false;
    volatile uint32_t* const seq = db->h_seq;
    for (;;) {
        // Per-iteration driver query is required so mapped pinned doorbell writes become host-visible.
        const cudaError_t q = cudaEventQuery(probe);
        if (!rang && *seq >= want) {
            rang = true;
            mid_graph = (q != cudaSuccess);
        }
        if (q == cudaSuccess) break;
        if (q != cudaErrorNotReady) {
            session_set_err_layer_cuda(err, tag, "query at layer ", layer, ": ", q);
            return false;
        }
        if (rang) break;
        STRATA_SPIN_PAUSE();
    }
    strata_load_fence();
    if (mid_graph_out != nullptr) *mid_graph_out = mid_graph;
    if (!rang) {
        session_set_err_layer(err, tag, "layer ", layer, " ended without ringing");
        return false;
    }
    return true;
}

bool finish_layer_post(SessionState& s, SessionGraphs& gr, int64_t l, int64_t k, int64_t n_embd,
                       size_t parts_bytes, float* y_miss, PoolFn pool, HitFn hits, void* user,
                       cudaStream_t cs, const char* tag, std::string& err) {
    const Doorbell* const db = s.db;
    if (hits != nullptr) hits(user, cs, HitPhase::Launch, db->h_ids, k);
    if (pool != nullptr) pool(user, db->h_x_f, db->h_ids, db->h_weights, n_embd, k, y_miss);
    if (parts_bytes > 0u) {
        const cudaError_t me = cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);
        if (me != cudaSuccess) {
            session_set_err_layer_cuda(err, tag, "copy parts[", l, "]: ", me);
            return false;
        }
    }
    if (hits != nullptr) hits(user, cs, HitPhase::Combine, nullptr, 0);
    const cudaError_t pe = cudaGraphLaunch(gr.posts[l], cs);
    if (pe != cudaSuccess) {
        session_set_err_layer_cuda(err, tag, "launch post[", l, "]: ", pe);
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

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi,
                       bool with_rope) {
    clamp_layer_range(g, layer_lo, layer_hi);
    // QSA layers are `l % interval == interval-1`, so exactly `bound / interval` of them live below `bound`
    const int64_t I = (std::max<int64_t>)(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t q_n = (std::max<int64_t>)(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = (std::max<int64_t>)((layer_hi - layer_lo) - (std::max<int64_t>)(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += gdn_buffers_bytes(g);
    n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    // If needed, one QSA state carries the RoPE table and the others borrow it.
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, with_rope) + (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();                       // the PLE's NG_HIST normalized history rows
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi, bool with_rope) {
    clamp_layer_range(g, layer_lo, layer_hi);
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    bool arena_overflow = false;
    auto take = [&](uint64_t bytes) -> uint8_t* {
        if (bytes > UINT64_MAX - used) { arena_overflow = true; return p; }
        uint8_t* r = p + used;
        const uint64_t sum = used + bytes;
        if (sum > UINT64_MAX - (SESSION_STATE_ALIGN - 1)) { arena_overflow = true; return p; }
        used = align_up(sum, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = (std::max<int64_t>)(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.qsa_ord0 = layer_lo / I;
    if (g.n_qsa_layers() > 0 && s.qsa_ord0 >= g.n_qsa_layers()) s.qsa_ord0 = g.n_qsa_layers() - 1;
    s.qsa_alloc = (std::max<int64_t>)(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = (std::max<int64_t>)((layer_hi - layer_lo) - q_n_range, 0);

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    // the QSA states are separate allocations carved from one arena, because `QsaState` is a struct of
    // pointers and `qsa_state_init` writes them - a contiguous array would need the arena to be laid out the
    // same way, which is a coupling with nothing to gain.  Only the range's ordinals are initialized; the
    // rest stay value-initialized nulls.  The FIRST ALLOCATED one (the session's primary, ordinal qsa_ord0)
    // owns the RoPE table (if present) which the other QSA layers and MTP borrow. The primary state still
    // exists in table-free mode, including ranges without a QSA layer, for prefill's other staging fields.
    const uint64_t first = qsa_state_bytes(g, max_cells, with_rope), rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? first + (uint64_t) (s.qsa_alloc - 1) * rest : 0);
    s.qsa_states = g.n_qsa_layers() > 0 ? new QsaState[(size_t) g.n_qsa_layers()]() : nullptr;
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    // Disk-backed INT8 KV streaming (when --kv-disk / STRATA_KV_DISK_DIR is set and slots < total pages):
    // one shared backing store for all QSA layers of the session, tracked via KvDiskRegistry (no header edits).
    std::shared_ptr<strata::kernels::KvDiskBacking> kv_disk_backing;
    {
        const std::string disk_dir = strata::core::kv_disk_configured_dir();
        if (!disk_dir.empty() && g.n_qsa_layers() > 0 && qsa_kv_resident() > 0 &&
            qsa_kv_int8() && !qsa_kv_q4() && !qsa_kv_hybrid()) {
            const strata::kernels::QsaShapes shapes = qsa_shapes(g);
            const int64_t pages = (max_cells + shapes.page_size - 1) / shapes.page_size;
            const int64_t slots = std::max<int64_t>(
                1024, (std::max(qsa_kv_resident(), qsa_kv_resident_min()) + shapes.page_size - 1) / shapes.page_size);
            if (slots < pages) {
                auto backing = std::make_shared<strata::kernels::KvDiskBacking>();
                std::string kerr;
                if (!backing->init(disk_dir, static_cast<int>(s.qsa_alloc), pages,
                                   strata::kernels::kKvDiskDefaultRingBlocks, kerr)) {
                    std::fprintf(stderr, "strata: kv_disk: init failed: %s\n", kerr.c_str());
                    delete[] s.qsa_states;
                    s.qsa_states = nullptr;
                    return 0;
                }
                strata::kernels::KvDiskQualityConfig qcfg;
                qcfg.codec = (strata::core::kv_disk_configured_mode() == "int8")
                                 ? strata::kernels::KvDiskCodec::Int8Lossless
                                 : strata::kernels::KvDiskCodec::K8V4WhtAsym;
                qcfg.crc32c_enabled = strata::core::kv_disk_crc_enabled();
                qcfg.lazy_spill_enabled = strata::core::kv_disk_lazy_spill_enabled();
                qcfg.sink_protect_blocks = strata::kernels::kKvDiskSinkBlocks;
                qcfg.lazy_spill_threshold_blocks = std::min<int64_t>(
                    slots, strata::kernels::kKvDiskDefaultRingBlocks / 2);
                backing->set_quality_config(qcfg);
                kv_disk_backing = std::move(backing);
                strata::kernels::KvDiskRegistry::instance().attach_session(&s, kv_disk_backing);
            }
        }
    }
    // a layer whose pinned RAM could not be had (KV streaming's host copy) is half-built: going on would have the
    // attention read null host pointers at the first request ("illegal memory access"), so the session fails here
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        QsaState& qst = s.qsa_states[s.qsa_ord0 + j];
        if (kv_disk_backing != nullptr) {
            strata::kernels::KvDiskRegistry::instance().attach_layer(
                &qst, kv_disk_backing.get(), static_cast<int>(j), strata::kernels::kKvDiskDefaultRingBlocks);
        }
        if (qsa_state_init(g, max_cells, qp + (j == 0 ? 0 : first + (uint64_t) (j - 1) * rest),
                           qst, j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0],
                           /*ring_cells=*/0, with_rope) == 0) {
            session_release(s);
            delete[] s.qsa_states;
            s.qsa_states = nullptr;
            return 0;
        }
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
    s.dispatch.gdn_state_stride = gdn_state_floats(g);
    s.dispatch.gdn_conv_offset = gdn_conv_offset_floats(g);
    s.dispatch.qsa_token_copy_bytes =
        static_cast<size_t>(strata::kernels::QsaTokenLayout(g.n_head).words) * sizeof(int32_t);
    s.dispatch.n_head = static_cast<size_t>(g.n_head);
    s.dispatch.qsa_interval = I;
    size_t parts_elems = 0, parts_bytes = 0, residual_elems = 0;
    const bool dims_ok = !arena_overflow && k >= 0 && g.n_embd >= 0 && g.hc >= 0 &&
                         checked_mul_size(static_cast<size_t>(k), static_cast<size_t>(g.n_embd), parts_elems) &&
                         checked_mul_size(parts_elems, sizeof(float), parts_bytes) &&
                         checked_mul_size(static_cast<size_t>(g.hc), static_cast<size_t>(g.n_embd), residual_elems);
    s.dispatch.parts_bytes = dims_ok ? parts_bytes : 0u;
    s.dispatch.residual_elems = dims_ok ? residual_elems : 0u;
    s.dispatch.valid = dims_ok;
    if (arena_overflow) {
        session_release(s);
        delete[] s.qsa_states;
        s.qsa_states = nullptr;
        return 0;
    }
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    strata::core::sota_session_emit_startup_banner_if_active("session");
#endif
    return used;
}

void session_release(SessionState& s) {
    const bool disk_active = strata::kernels::KvDiskRegistry::instance().active_count() > 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        if (disk_active)
            strata::kernels::KvDiskRegistry::instance().detach_layer(&q);
        if (q.owns_rope) {
            strata::kernels::rope_table_release(q.cos_tab);
            q.owns_rope = false;
        }
    }
    if (disk_active)
        strata::kernels::KvDiskRegistry::instance().detach_session(&s);
    s.dispatch.valid = false;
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
    const size_t embd_elems = g.n_embd > 0 ? static_cast<size_t>(g.n_embd) : 0u;
    const size_t embd_bytes = embd_elems * sizeof(float);
    if (R_init != nullptr) {
        if (s.block.R != nullptr && embd_bytes > 0u) {
            for (int64_t c = 0; c < g.hc; ++c)
                cudaMemcpyAsync(s.block.R + static_cast<size_t>(c) * embd_elems, R_init, embd_bytes,
                                cudaMemcpyDeviceToDevice, cs);
        }
    } else if (s.block.R != nullptr) {
        const size_t res_elems = s.dispatch.valid ? s.dispatch.residual_elems
                                                  : (g.hc > 0 ? static_cast<size_t>(g.hc) * embd_elems : 0u);
        const size_t res_bytes = res_elems * sizeof(float);
        if (res_bytes > 0u) cudaMemsetAsync(s.block.R, 0, res_bytes, cs);
    }
    // every owned GDN layer's recurrence and conv history
    if (s.gdn_alloc > 0 && s.gdn_state != nullptr) {
        const uint64_t stride = s.dispatch.valid ? s.dispatch.gdn_state_stride : gdn_state_floats(g);
        const size_t gdn_bytes = static_cast<size_t>(s.gdn_alloc) * static_cast<size_t>(stride) * sizeof(float);
        if (gdn_bytes > 0u) cudaMemsetAsync(s.gdn_state, 0, gdn_bytes, cs);
    }
    // and every owned QSA layer's cache and indexer
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (auto backing = strata::kernels::KvDiskRegistry::instance().find_session(&s))
            backing->reset_state();
    }
    QsaState* const qsa_base = s.qsa_states != nullptr ? (s.qsa_states + s.qsa_ord0) : nullptr;
    for (int64_t j = 0; qsa_base != nullptr && j < s.qsa_alloc; ++j) qsa_state_zero(qsa_base[j], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    if (s.ple_hist != nullptr && ple_hist_bytes() > 0u) {
        cudaMemsetAsync(s.ple_hist, 0, static_cast<size_t>(ple_hist_bytes()), cs);
    }
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

/// Sets `s.gdn.state`/`conv_state` for `layer`, which is what makes one layer's GDN state its own.  Shared by
/// the direct and captured paths so the two cannot disagree about which slice a layer owns.
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) {
    if (is_qsa_layer(g, layer)) return;
    const int64_t I = s.dispatch.valid ? s.dispatch.qsa_interval : (std::max<int64_t>)(g.qsa_interval, 1);
    const uint64_t stride = s.dispatch.valid ? s.dispatch.gdn_state_stride : gdn_state_floats(g);
    const uint64_t conv_off = s.dispatch.valid ? s.dispatch.gdn_conv_offset : gdn_conv_offset_floats(g);
    const int64_t gdn_index = layer - layer / I;
    s.gdn.state = s.gdn_state + static_cast<size_t>(gdn_index - s.gdn_ord0) * stride;
    s.gdn.conv_state = s.gdn.state + conv_off;
}

/// The per-token staging every QSA layer's captured H2D reads FROM.  Must run before each replay: the graphs
/// captured the SOURCE POINTER, not the value, and that is exactly why the buffers are pinned and fixed.
void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) {
    if (s.qsa_alloc <= 0 || s.qsa_states == nullptr) return;
    const strata::kernels::QsaShapes sh = qsa_shapes(g);
    const int32_t p = static_cast<int32_t>(pos_base + pos);
    const size_t n_head = s.dispatch.valid ? s.dispatch.n_head : static_cast<size_t>(g.n_head);
    const size_t copy_bytes =
        s.dispatch.valid ? s.dispatch.qsa_token_copy_bytes
                         : static_cast<size_t>(strata::kernels::QsaTokenLayout(g.n_head).words) * sizeof(int32_t);
    QsaState* const qsa_base = s.qsa_states + s.qsa_ord0;
    QsaState& q0 = qsa_base[0];
    if (q0.host_step != nullptr) qsa_step_fill(q0.host_step, pos, sh);
    if (q0.host_pos != nullptr) std::fill_n(q0.host_pos, n_head, p);
    const int32_t* const src = q0.host_pos;
    if (copy_bytes > 0u && src != nullptr) {
        for (int64_t j = 1; j < s.qsa_alloc; ++j) {
            if (qsa_base[j].host_pos != nullptr && qsa_base[j].host_pos != src) {
                std::memcpy(qsa_base[j].host_pos, src, copy_bytes);
            }
        }
    }
}

bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split, int64_t layer_lo, int64_t layer_hi) {
    if (gr.captured) return true;
    if (g.n_layers < 0) {
        err.assign("session_capture: invalid n_layers");
        return false;
    }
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
    gr.cap = g.n_layers;
    auto cleanup_capture = [&]() {
        destroy_graph_array(gr.execs, g.n_layers);
        destroy_graph_array(gr.posts, g.n_layers);
        destroy_graph_array(gr.preA, g.n_layers);
        destroy_graph_array(gr.preB, g.n_layers);
        for (int k = 0; k < 5; ++k) destroy_graph_array(gr.preP[k], g.n_layers);
        gr.split_captured = false;
        gr.parts_dev = nullptr;
        gr.n = 0;
        gr.cap = 0;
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

    if (layer_lo < layer_hi && s.qsa_states == nullptr) {
        cleanup_capture();
        err = "session_capture: QSA state array is null";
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
                session_set_err_layer(err, "session_capture: ", "begin failed at layer ", l, nullptr);
                return false;
            }
            if (!err.empty()) err.clear();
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
                std::string detail = std::move(err);
                err.assign("session_capture: ");
                err.append(what);
                err.append(" layer ");
                session_append_i64(err, l);
                err.append(": ");
                err.append(detail);
                return false;
            }
            if (ce != cudaSuccess) {
                if (graph != nullptr) cudaGraphDestroy(graph);
                err.assign("session_capture: ");
                err.append(what);
                err.append(" layer ");
                session_append_i64(err, l);
                err.append(": ");
                err.append(cudaGetErrorString(ce));
                err.append(" (a synchronous call in the layer?)");
                return false;
            }
            const cudaError_t ie = cudaGraphInstantiate(out, graph, 0);
            cudaGraphDestroy(graph);
            if (ie != cudaSuccess) {
                session_set_err_layer(err, "session_capture: ", "instantiate failed at layer ", l, nullptr);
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
    if (!gr.captured || gr.n != g.n_layers) { err.assign("session_replay: not captured"); return false; }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    const int64_t n_layers = g.n_layers;
    const cudaGraphExec_t* const execs = gr.execs;
    for (int64_t l = 0; l < n_layers; ++l) {
        const cudaError_t e = cudaGraphLaunch(execs[l], cs);
        if (e != cudaSuccess) {
            session_set_err_layer_cuda(err, "session_replay: ", "layer ", l, ": ", e);
            return false;
        }
    }
    return true;
}

bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                         SessionGraphs& gr, void* stream, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers || gr.posts == nullptr) {
        err.assign("session_replay_full: not captured with post graphs");
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    const int64_t n_layers = g.n_layers;
    const cudaGraphExec_t* const execs = gr.execs;
    const cudaGraphExec_t* const posts = gr.posts;
    for (int64_t l = 0; l < n_layers; ++l) {
        // `pre[l]` then `post[l]`, in the order `session_loop` uses.  The two are ordered on one stream, and
        // `post[l]` reads what `pre[l]` wrote, so they cannot be reordered or run concurrently.
        cudaError_t e = cudaGraphLaunch(execs[l], cs);
        if (e != cudaSuccess) {
            session_set_err_layer_cuda(err, "session_replay_full: ", "pre[", l, "]: ", e);
            return false;
        }
        e = cudaGraphLaunch(posts[l], cs);
        if (e != cudaSuccess) {
            session_set_err_layer_cuda(err, "session_replay_full: ", "post[", l, "]: ", e);
            return false;
        }
    }
    return true;
}

void session_graphs_free(SessionGraphs& gr) {
    const int64_t destroy_n = gr.cap > 0 ? gr.cap : gr.n;
    destroy_graph_array(gr.execs, destroy_n);
    destroy_graph_array(gr.posts, destroy_n);
    destroy_graph_array(gr.preA, destroy_n);
    destroy_graph_array(gr.preB, destroy_n);
    for (int k = 0; k < 5; ++k) destroy_graph_array(gr.preP[k], destroy_n);
    gr.split_captured = false;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.cap = 0;
    gr.captured = false;
}

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string& err) {
    if (y_miss != nullptr || probe != nullptr) {
        err.assign("SessionLoopScratch::init: already initialised");
        return false;
    }
    parts_bytes = parts_bytes_in;
    // MAPPED as well as pinned: the token graph's handoff kernel reads it through its device pointer.
    if (strata::core::host_alloc_guarded((void**) &y_miss, parts_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        parts_bytes = 0;
        err.assign("SessionLoopScratch: cudaHostAlloc for the pool's staging failed");
        return false;
    }
    parts_capacity = parts_bytes;
    if (parts_bytes > 0u) std::memset(y_miss, 0, parts_bytes);
    if (cudaEventCreateWithFlags(&probe, cudaEventDisableTiming) != cudaSuccess) {
        err.assign("SessionLoopScratch: cudaEventCreateWithFlags failed");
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

bool SessionLoopScratch::ensure(size_t parts_bytes_in, std::string& err) {
    if (y_miss != nullptr && probe != nullptr && parts_capacity >= parts_bytes_in) {
        parts_bytes = parts_bytes_in;
        if (parts_bytes > 0u) std::memset(y_miss, 0, parts_bytes);
        return true;
    }
    free();
    return init(parts_bytes_in, err);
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
    if (y_miss != nullptr) { strata::core::host_free_guarded(y_miss); y_miss = nullptr; }
    parts_bytes = 0;
    parts_capacity = 0;
    alesha_host_r.clear();
    alesha_host_r.shrink_to_fit();
}

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  PoolFn pool, HitFn hits, void* user, bool overlap, void* stream, std::string& err,
                  float* dump_layers, SessionLoopScratch* scratch) {
    const int64_t n_layers = g.n_layers;
    if (!gr.captured || gr.n != n_layers) { err.assign("session_loop: not captured"); return false; }
    if (gr.parts_dev == nullptr) { err.assign("session_loop: the graphs were captured without a parts buffer"); return false; }
    if (s.db == nullptr) { err.assign("session_loop: no doorbell; the loop has nothing to poll"); return false; }

    cudaStream_t cs = (cudaStream_t) stream;
    const int64_t k = s.k;
    const int64_t n_embd = g.n_embd;
    if (k < 0 || n_embd < 0) {
        err.assign("session_loop: invalid k or n_embd");
        return false;
    }
    size_t parts_bytes = 0;
    if (s.dispatch.valid) {
        parts_bytes = s.dispatch.parts_bytes;
    } else {
        size_t parts_elems = 0;
        if (!checked_mul_size(static_cast<size_t>(k), static_cast<size_t>(n_embd), parts_elems) ||
            !checked_mul_size(parts_elems, sizeof(float), parts_bytes)) {
            err.assign("session_loop: parts_bytes overflow");
            return false;
        }
    }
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
        err.assign("session_loop: the scratch was sized for a different k or n_embd");
        return false;
    }

    float* const y_miss = scratch->y_miss;
    const cudaEvent_t probe = scratch->probe;
    const Doorbell* const db = s.db;
    const cudaGraphExec_t* const execs = gr.execs;

    if (parts_bytes > 0u) {
        if (const cudaError_t ze = cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);
            ze != cudaSuccess) {
            session_set_err_cuda(err, "session_loop: initial parts copy: ", ze);
            return false;
        }
    }
    doorbell_reset(*db);
    uint32_t expected = 0;

    auto launch_pre = [&](int64_t l, const char* tag, std::string& lerr) -> bool {
        const cudaError_t le = cudaGraphLaunch(execs[l], cs);
        if (le != cudaSuccess) {
            session_set_err_layer_cuda(lerr, tag, "launch pre[", l, "]: ", le);
            return false;
        }
        const cudaError_t re = cudaEventRecord(probe, cs);
        if (re != cudaSuccess) {
            session_set_err_layer_cuda(lerr, tag, "event record[", l, "]: ", re);
            return false;
        }
        return true;
    };

    // Optional alesha-v3 recurrent-depth loop path (default OFF; stock path below unchanged when inactive).
    if (s.alesha_loop != nullptr && s.alesha_loop->is_active()) {
        if (n_layers != strata::loop::alesha_v3::kNumLayers ||
            g.hc != strata::loop::alesha_v3::kNumStreams ||
            n_embd != strata::loop::alesha_v3::kHiddenDim) {
            err.assign("session_loop: alesha-v3 requires Qwen4-35B-A3B geometry (n_layers=40, hc=4, n_embd=2048)");
            return false;
        }
        constexpr const char* kAleshaTag = "session_loop: alesha-v3 ";
        const size_t r_bytes = static_cast<size_t>(strata::loop::alesha_v3::kStateDim) * sizeof(float);
        auto run_gpu_layer = [&](int l, std::string& lerr) -> bool {
            return launch_pre(l, kAleshaTag, lerr) &&
                   poll_doorbell(db, probe, ++expected, l, kAleshaTag, lerr, nullptr) &&
                   finish_layer_post(s, gr, l, k, n_embd, parts_bytes, y_miss, pool, hits, user, cs, kAleshaTag, lerr);
        };
        if (s.alesha_gpu != nullptr && s.alesha_gpu->base != nullptr) {
            const int T = s.alesha_loop->passes();
            const auto& cfg = s.alesha_loop->adapter().config();
            for (int l = 0; l < strata::loop::alesha_v3::kCoreStartLayer; ++l)
                if (!run_gpu_layer(l, err)) return false;
            if (cudaMemcpyAsync(s.alesha_gpu->a_prelude, s.R, r_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err.assign("session_loop: alesha-v3 prelude D2D failed");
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
                    err.assign("session_loop: alesha-v3 s_prev D2D failed");
                    return false;
                }
            }
            for (int l = strata::loop::alesha_v3::kCoreEndLayer; l < strata::loop::alesha_v3::kNumLayers; ++l)
                if (!run_gpu_layer(l, err)) return false;
            if (cudaStreamSynchronize(cs) != cudaSuccess) { err.assign("session_loop: alesha-v3 GPU final sync"); return false; }
            return true;
        }
        // Reuse pre-reserved scratch vector on SessionLoopScratch (zero per-token heap churn).
        std::vector<float>& h_R = scratch->alesha_host_r;
        if (h_R.size() != static_cast<size_t>(strata::loop::alesha_v3::kStateDim)) {
            h_R.resize(static_cast<size_t>(strata::loop::alesha_v3::kStateDim));
        }
        if (cudaMemcpyAsync(h_R.data(), s.R, r_bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err.assign("session_loop: alesha-v3 initial R D2H failed");
            return false;
        }
        auto run_single_layer = [&](int l, int /*pass_idx*/, int /*state_slot*/, float* R_host, std::string& lerr) -> bool {
            if (cudaMemcpyAsync(s.R, R_host, r_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                session_set_err_layer(lerr, kAleshaTag, "R H2D failed at layer ", l, nullptr);
                return false;
            }
            if (!run_gpu_layer(l, lerr)) return false;
            if (cudaMemcpyAsync(R_host, s.R, r_bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                session_set_err_layer(lerr, kAleshaTag, "R D2H failed after layer ", l, nullptr);
                return false;
            }
            return true;
        };
        if (!s.alesha_loop->execute_40_layers(h_R.data(), run_single_layer, err)) return false;
        if (cudaMemcpyAsync(s.R, h_R.data(), r_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err.assign("session_loop: alesha-v3 final R H2D failed");
            return false;
        }
        return true;
    }

    const size_t dump_elems = s.dispatch.valid ? s.dispatch.residual_elems
                                               : static_cast<size_t>(g.hc) * static_cast<size_t>(n_embd);
    const size_t dump_bytes = dump_elems * sizeof(float);
    if (dump_layers != nullptr) {
        const cudaError_t de = cudaMemcpyAsync(dump_layers, s.R, dump_bytes, cudaMemcpyDeviceToHost, cs);
        if (de != cudaSuccess) {
            session_set_err_cuda(err, "session_loop: dump the input residual: ", de);
            return false;
        }
    }
    constexpr const char* kLoopTag = "session_loop: ";
    if (!launch_pre(0, kLoopTag, err)) return false;

    // Wave s11p37: process-lifetime cache (no test toggles STRATA_SESSION_SKIP_TIMING dynamically).
    static const bool skip_timing = session_env_flag_enabled("STRATA_SESSION_SKIP_TIMING");
    using Clock = std::chrono::steady_clock;
    Clock::time_point t_launch{};
    int64_t ring_ns = 0;
    int64_t host_ns = 0;
    if (!skip_timing) t_launch = Clock::now();

    for (int64_t l = 0; l < n_layers; ++l) {
        bool mid_graph = false;
        if (!poll_doorbell(db, probe, ++expected, l, kLoopTag, err, &mid_graph)) return false;
        if (mid_graph) ++gr.rings_mid_graph;
        Clock::time_point t_ring{};
        if (!skip_timing) {
            t_ring = Clock::now();
            ring_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t_ring - t_launch).count();
        }

        if (!finish_layer_post(s, gr, l, k, n_embd, parts_bytes, y_miss, pool, hits, user, cs, kLoopTag, err))
            return false;

        if (dump_layers != nullptr) {
            const cudaError_t de = cudaMemcpyAsync(dump_layers + static_cast<size_t>(l + 1) * dump_elems, s.R,
                                                   dump_bytes, cudaMemcpyDeviceToHost, cs);
            if (de != cudaSuccess) {
                session_set_err_layer_cuda(err, kLoopTag, "dump layer ", l, ": ", de);
                return false;
            }
        }
        if (!overlap && cudaStreamSynchronize(cs) != cudaSuccess) {
            session_set_err_layer(err, kLoopTag, "sync at layer ", l, nullptr);
            return false;
        }
        if (l + 1 < n_layers && !launch_pre(l + 1, kLoopTag, err)) return false;
        if (!skip_timing) {
            const Clock::time_point t_end = Clock::now();
            host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_ring).count();
            t_launch = t_end;
        }
    }
    if (!skip_timing) {
        gr.ms_to_ring += static_cast<double>(ring_ns) * 1e-6;
        gr.ms_host += static_cast<double>(host_ns) * 1e-6;
    }
    if ((!overlap || dump_layers != nullptr) && cudaStreamSynchronize(cs) != cudaSuccess) {
        err.assign("session_loop: final sync");
        return false;
    }
    return true;
}

bool session_token(const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base,
                   SessionState& s, const float* parts, void* stream, bool sync_every_layer,
                   std::string& err) {
    cudaStream_t cs = (cudaStream_t) stream;
    const int64_t n_layers = g.n_layers;
    const int64_t qsa_interval = s.dispatch.valid ? s.dispatch.qsa_interval : (std::max<int64_t>)(g.qsa_interval, 1);
    const int64_t qsa_target = qsa_interval - 1;
    const uint64_t gdn_stride = s.dispatch.valid ? s.dispatch.gdn_state_stride : gdn_state_floats(g);
    const uint64_t gdn_conv_off = s.dispatch.valid ? s.dispatch.gdn_conv_offset : gdn_conv_offset_floats(g);
    const PleRun* const ple_ptr = s.ple.ready() ? &s.ple : nullptr;
    if (s.layer_lo != 0 || s.layer_hi != g.n_layers || s.gdn_ord0 != 0 || s.qsa_ord0 != 0) {
        err = "session_token: split-range sessions are not supported";
        return false;
    }
    QsaState* const qsa_states = s.qsa_states;
    if (n_layers > 0 && qsa_states == nullptr) {
        err = "session_token: QSA state array is null";
        return false;
    }
    QsaState* const qsa_primary_state = qsa_states != nullptr ? &qsa_states[s.qsa_primary()] : nullptr;
    int64_t qsa_index = 0;
    int64_t gdn_index = 0;
    int64_t qsa_rem = 0;
    if (!err.empty()) err.clear();

    // One-time read-only probe of Strata 0.2.36 spec policy & unified dispatch active mask.
    // Preserves exact greedy/deterministic semantics when opt-in env toggles are off.
    static std::atomic<bool> s_spec0236_probed{false};
    if (!s_spec0236_probed.load(std::memory_order_relaxed) &&
        !s_spec0236_probed.exchange(true, std::memory_order_relaxed)) {
        const uint32_t spec_mask = ::strata::spec::unified_dispatch::active_module_mask();
        const int cpu_override = ::strata::spec::spec_cpu_env_override();
        const bool cpu_spec_allowed = ::strata::spec::spec_allow_cpu_experts(0.0f, false, cpu_override);
        const bool skip_empty_rollback = ::strata::spec::should_skip_spec_rollback(0u, 0u);
        if (session_env_flag_enabled("STRATA_SPEC_DISPATCH_LOG")) {
            std::fprintf(stderr, "strata session: %s cpu_spec=%d skip_empty_rb=%d\n",
                         ::strata::spec::unified_dispatch::dispatch_summary().c_str(),
                         cpu_spec_allowed ? 1 : 0,
                         skip_empty_rollback ? 1 : 0);
        }
        (void) spec_mask;
    }

    for (int64_t l = 0; l < n_layers; ++l) {
        const bool qsa = (qsa_rem == qsa_target);
        if (qsa) {
            qsa_rem = 0;
        } else {
            ++qsa_rem;
            s.gdn.state = s.gdn_state + static_cast<size_t>(gdn_index - s.gdn_ord0) * gdn_stride;
            s.gdn.conv_state = s.gdn.state + gdn_conv_off;
            ++gdn_index;
        }
        QsaState& qst = qsa ? qsa_states[qsa_index++] : *qsa_primary_state;
        if (!err.empty()) err.clear();
        if (!block_layer(tables, g, l, pos, pos_base, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                         s.block, parts, stream, err, nullptr, ple_ptr)) {
            session_prepend_layer_err(err, l);
            return false;
        }

        if (sync_every_layer) {
            // THE DEBUG MODE, and its cost is the point: it is a real synchronisation after every layer, which
            // P2.X3 forbids in the fast path.  It exists to turn an ASYNCHRONOUS error - a kernel reading a
            // buffer a later layer wrote, or an out-of-range launch - into a failure AT THE LAYER THAT CAUSED
            // IT, instead of a wrong number 40 layers later or at the end of the token.
            const cudaError_t e = cudaStreamSynchronize(cs);
            if (e != cudaSuccess) {
                session_set_err_layer_cuda(err, "", "layer ", l, ": ", e);
                return false;
            }
        }
    }
    return true;
}


#include "session_token_graph.inl"

}  // namespace strata::core
