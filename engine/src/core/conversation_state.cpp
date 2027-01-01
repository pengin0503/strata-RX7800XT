#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/checkpoint_dma_ring.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/platform/host_helpers.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_trace.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>

namespace strata::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

bool sync_private_stream(std::string& error) {
    (void)error;
    conversation_detail::drain_existing_copy_stream("conversation running-state DMA completion");
    progress_beat();
    return true;
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error, bool queued = false) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    if (dst == src) return true;
    const auto status = conversation_detail::copy_nonblocking(dst, src, bytes, queued);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// Ensures any queued copies on the private stream finish before releasing locks or returning on error paths.
struct PrivateStreamGuard {
    bool armed = false;
    ~PrivateStreamGuard() {
        if (!armed) return;
        conversation_detail::drain_existing_copy_stream("conversation running-state DMA error cleanup");
        (void) cudaGetLastError();
    }
};

// The session's carve (#216): `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) (std::max<int64_t>)(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    const size_t layers=owned_qsa(ss);
    const bool index=g.has_indexer()&&layers!=0;
    const auto block=index?strata::kernels::qsa_real_shapes().idx_block:0;
    if (index && block <= 0) return fail(error, "invalid indexer block size");
    for(size_t j=0;j<layers;++j) {
        const auto& st = owned(ss, j);
        if (st.max_cells < 0 || tokens > (uint64_t) st.max_cells)
            return fail(error, "invalid attention running-state target");
        if (!index) continue;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) (std::max<int64_t>)(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool checkpoint_payload(const ConversationCheckpoint& c, const SessionState& ss,
                        const ConversationStateSizes& z,std::string& error,bool images_validated=false) {
    const size_t layers=owned_qsa(ss);
    size_t tails=0,dead=0,positions=0;
    if(!product(tails,{layers,z.tail})||!product(dead,{layers,z.dead})||!product(positions,{layers,z.block_pos})||
       c.gdn.size()!=z.gdn||c.ple.size()!=(ss.ple_hist?z.ple:0)||
       c.tails.size()!=tails||c.dead.size()!=dead||c.block_pos.size()!=positions||
       (!images_validated&&!image_keys(c.imgs,c.ids.size())))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

// The view has already validated the running-state targets at its largest
// extent. Every nonempty prefix has <= that extent; the target capacity
// and checked pooled-row requirements are monotone. Payloads and identities
// still need individual validation.
bool checkpoint_in_view(const ConversationCheckpoint& c, const ConversationView& view,
                        const SessionState& ss, const ConversationStateSizes& z, std::string& error) {
    if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
        !token_prefix_equal(c.ids, view.ids, c.ids.size()))
        return fail(error, "checkpoint is not a live token prefix");
    // The live images are already validated and strictly sorted. Exact
    // equality with the length-delimited prefix proves order/bounds too;
    // avoid validating the same checkpoint images in a second pass.
    const auto end=std::lower_bound(view.images.begin(),view.images.end(),c.ids.size(),
        [](const auto& key,size_t tokens){return uint64_t(key.start)<tokens;});
    if(size_t(end-view.images.begin())!=c.imgs.size())
        return fail(error,"checkpoint image prefix differs");
    if(!std::equal(c.imgs.begin(),c.imgs.end(),view.images.begin()))
        return fail(error,"checkpoint image identity differs");
    return checkpoint_payload(c,ss,z,error,true);
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints)
        if (!checkpoint_in_view(c, view, ss, z, error)) return false;
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()})
        if (!add(total, n)) return false;
    return true;
}

void set_ple_prev_from_ids(SessionState& ss, const std::vector<int32_t>& ids) {
    const size_t tokens = ids.size();
    ss.ple_prev[0] = tokens >= 2 ? ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? ids[tokens - 1] : -1;
}

bool park_trace_on() {
    const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_PARK_TRACE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return cached;
}

double elapsed_ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void join_snapshot_transfers(const SavedConversation& image, bool live) {
    // Only the owners of unfinished host payloads need to join. An
    // empty recurrent-state vector (pure attention) must not accidentally
    // request the global nullptr/all-checkpoints barrier.
    // Borrowing reads K/V alone. Neither operation reads sibling checkpoint
    // payloads. Their owners retain independent completion receipts.
    if (live && image.live_pending) image.wait_live();
    conversation_park_join_for(image);
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (int64_t dim : key)
        if (dim < 0) return fail(error, "invalid model geometry");
    if (g.n_embd <= 0 || g.qsa_interval <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 ||
        (g.idx_q_heads == 0) != (g.idx_key_dim == 0) || (g.hc == 0) != (g.hc_lr == 0) ||
        (g.n_expert > 0 && g.n_ff <= 0))
        return fail(error, "invalid model geometry");
    if (g.n_gdn_layers() < 0 || g.n_qsa_layers() < 0) return fail(error, "invalid model geometry");
    // Dense attention and non-indexed GQA families have no sparse indexer,
    // and pure-attention families have no recurrent state. Do not require
    // absent feature dimensions or invent their checkpoint bytes.
    if (g.n_gdn_layers() > 0) {
        if (g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 || g.ssm_v_heads <= 0 ||
            g.ssm_d_conv <= 0 || g.ssm_conv_channels <= 0 || g.ssm_value_dim <= 0)
            return fail(error, "invalid recurrent model geometry");
        size_t recurrence = 0, convolution = 0;
        if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
            !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
            !add(recurrence, convolution) ||
            !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}))
            return fail(error, "running-state byte count overflow");
    }
    if (!product(z.ple, {strata::kernels::NG_HIST, strata::kernels::NG_HC_DIM, sizeof(float)}))
        return fail(error, "PLE byte count overflow");
    if (g.has_indexer()) {
        const auto idx_block = strata::kernels::qsa_real_shapes().idx_block;
        if (idx_block < 1) return fail(error, "invalid indexer block size");
        if (!product(z.tail, {(uint64_t) (idx_block - 1), (uint64_t) g.idx_key_dim, sizeof(float)}) ||
            !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "running-state byte count overflow");
        z.block_pos = sizeof(int32_t);
    }
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    return checkpoint_payload(c, ss, z, error);
}

namespace {
struct CkptAsync {
    std::mutex mu;
    std::future<cudaError_t> pending;
    std::atomic<const void*> dst{nullptr}; // published live copy destination
    void* stage = nullptr;
    void* host = nullptr;   // pinned: the DMA lands here, then a plain memcpy (no driver staging beside the decode)
    cudaStream_t stream = nullptr;
    cudaEvent_t done[2] = {nullptr, nullptr};
    size_t cap = 0;
    int dev = -1;
};
CkptAsync& ckpt_async() { static CkptAsync a; return a; }
std::atomic<void (*)(int)> ckpt_test_hook{nullptr};   // (conversation_checkpoint_test_hook: tests only)
void ckpt_test_point(int point) {
    if (void (*h)(int) = ckpt_test_hook.load(std::memory_order_acquire)) h(point);
}
// STRATA_CKPT_VRAM_SLOTS=N (with STRATA_CKPT_ASYNC): the last N saved GDN states stay in VRAM (allocated only while
// more than 1.5 GB stays free); a restore of a checkpoint whose tag a slot holds copies device to device.
struct VramSlot { void* p = nullptr; size_t n = 0; uint64_t tag = 0, used = 0; int dev = -1; };
struct VramSlots { std::vector<VramSlot> s; uint64_t clock = 0, next_tag = 0; };
VramSlots& vram_slots() { static VramSlots v; return v; }
int parse_env_int_clamped(const char* name, int fallback, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE) return fallback;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return fallback;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<int>(parsed);
}
int vram_slots_n() {
    static const int cached = parse_env_int_clamped("STRATA_CKPT_VRAM_SLOTS", 0, 0, 16);
    return cached;
}
// a slot for `n` bytes on `dev`: a free one, a new one if VRAM allows, else the least recently used (nullptr: none)
VramSlot* vram_slot_for(size_t n, int dev) {
    const int limit = vram_slots_n();
    if (n == 0 || limit <= 0) return nullptr;
    VramSlots& v = vram_slots();
    VramSlot* best = nullptr;
    for (VramSlot& x : v.s)
        if (x.dev == dev && x.n == n && (best == nullptr || x.used < best->used)) best = &x;
    if ((int) v.s.size() < limit) {
        size_t fr = 0, tot = 0;
        constexpr size_t kHeadroom = (size_t) 3 << 29;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > kHeadroom && fr - kHeadroom > n) {
            if (v.s.capacity() < static_cast<size_t>(limit)) v.s.reserve(static_cast<size_t>(limit));
            VramSlot x;
            if (cudaMalloc(&x.p, n) == cudaSuccess) { x.n = n; x.dev = dev; v.s.push_back(x); return &v.s.back(); }
        }
        (void) cudaGetLastError();
    }
    return best;
}
bool ckpt_async_on() {
    const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_CKPT_ASYNC");
        return v != nullptr && v[0] == '1';
    }();
    return cached;
}
// STRATA_CKPT_GATHER=1 (CUDA, opt-in): the small running-state vectors (ple, then each layer's indexer tail, dead row
// and block position: 1 + 3 x layers pieces) are gathered device to device into one buffer, allocated once, and
// fetched with ONE copy into a pinned buffer, then copied into the vectors.  A small D2H copy issued while the
// checkpoint DMA (STRATA_CKPT_ASYNC) is in flight waits behind the 4 MiB piece on the copy engine: one such wait
// instead of 37.  The same bytes in the same places.  One set of buffers: the mutex serializes the saves a layer
// split runs on one thread per stage (STRATA_CKPT_THREADS), which otherwise gather through the same buffer.
struct CkptGather { std::mutex mu; void* stage = nullptr; void* host = nullptr; size_t cap = 0; int dev = -1; };
CkptGather& ckpt_gather() { static CkptGather a; return a; }
bool ckpt_gather_on() {
    return ::strata::platform::env_bool("STRATA_CKPT_GATHER", false);
}
// 1: the vectors are filled; 0: no buffers (the caller copies them one by one); -1: a copy failed (`error` set)
int ckpt_gather_small(ConversationCheckpoint& c, const SessionState& ss, const ConversationStateSizes& z,
                      size_t layers, std::string& error) {
    const size_t ple = c.ple.size(), tails = c.tails.size(), dead = c.dead.size(), block_pos = c.block_pos.size();
    size_t total = 0;
    for (size_t part : {ple, tails, dead, block_pos})
        if (!add(total, part)) { fail(error, "checkpoint gather byte count overflow"); return -1; }
    if (total == 0) return 1;
    CkptGather& a = ckpt_gather();
    std::lock_guard<std::mutex> lk(a.mu);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    if (a.stage != nullptr && (a.cap < total || a.dev != dev)) {
        const int cur = dev;
        (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host); (void) cudaSetDevice(cur);
        a.stage = a.host = nullptr; a.cap = 0;
    }
    if (a.stage == nullptr) {
        if (cudaMalloc(&a.stage, total) == cudaSuccess && cudaMallocHost(&a.host, total) == cudaSuccess) { a.cap = total; a.dev = dev; }
        else { if (a.stage) (void) cudaFree(a.stage); if (a.host) (void) cudaFreeHost(a.host); a.stage = a.host = nullptr; a.cap = 0; }
        (void) cudaGetLastError();
        if (a.stage == nullptr) return 0;
    }
    PrivateStreamGuard gguard;
    auto gcopy = [&](void* dst, const void* src, size_t bytes) {
        if (!bytes) return true;
        gguard.armed = true;
        return copy(dst, src, bytes, error, true);
    };
    // the pieces in the vectors' order, queued on the private stream (in order), then the one copy to the host
    uint8_t* s = (uint8_t*) a.stage;
    if (!gcopy(s, ss.ple_hist, ple)) return -1;
    for (size_t j = 0; z.block_pos && j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!gcopy(s + ple + j * z.tail, st.idx_tail, z.tail) ||
            !gcopy(s + ple + tails + j * z.dead, st.idx_dead, z.dead) ||
            !gcopy(s + ple + tails + dead + j * z.block_pos, st.idx_block_pos, z.block_pos)) return -1;
    }
    if (!copy(a.host, a.stage, total, error)) return -1;
    gguard.armed = false;
    const uint8_t* h = (const uint8_t*) a.host;
    if (ple) std::memcpy(c.ple.data(), h, ple);
    if (tails) std::memcpy(c.tails.data(), h + ple, tails);
    if (dead) std::memcpy(c.dead.data(), h + ple + tails, dead);
    if (block_pos) std::memcpy(c.block_pos.data(), h + ple + tails + dead, block_pos);
    return 1;
}
// the copy in flight (all of them: only == nullptr; else only the one writing `only`) has landed; the caller holds a.mu
void join_locked(CkptAsync& a, const void* only) {
    if (a.pending.valid() && (only == nullptr || only == a.dst.load(std::memory_order_relaxed))) {
        // Every existing caller of join assumes that c.gdn is complete.
        // There is no recoverable error channel on this void API. A partial
        // recurrent state must never become a restored or disk-saved prefix.
        cudaError_t e = cudaSuccess;
        try { e = a.pending.get(); }
        catch (...) { exit_device_error("STRATA_CKPT_ASYNC", "background checkpoint copy threw"); }
        if (e != cudaSuccess)
            exit_device_error("STRATA_CKPT_ASYNC checkpoint copy", cudaGetErrorString(e));
        a.dst.store(nullptr,std::memory_order_release);
    }
}
}  // namespace

void conversation_checkpoint_test_hook(void (*hook)(int point)) { ckpt_test_hook.store(hook, std::memory_order_release); }

void conversation_checkpoint_join(const void* only) {
    CkptAsync& a = ckpt_async();
    // Selective joins avoid the mutex entirely if a different image
    // owns the in-flight copy. Acquire also observes the completed
    // prior write when the publisher clears/reuses its destination.
    if(only&&a.dst.load(std::memory_order_acquire)!=only)return;
    std::lock_guard<std::mutex> lk(a.mu);
    join_locked(a, only);
}

namespace {
// conversation_checkpoint_save; `staged` (STRATA_CKPT_ASYNC): the GDN bytes land in `c.gdn` on the background thread
// after this returns (conversation_checkpoint_join waits for them)
bool checkpoint_save(ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error,
                     bool& staged) {
    staged = false;
    const bool atr = park_trace_on();
    const auto tick = [atr] { return atr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}; };
    const auto j0 = tick();
    // Overwriting a recycled image waits only for its own payload.
    // The async branch separately serializes the global staging ring
    // with join_locked under the same mutex before it reuses anything.
    c.wait_gdn();
    c.gdn_completion=nullptr;
    if (atr) std::fprintf(stderr, "strata parktrace: save join %.2f ms\n", elapsed_ms(j0, std::chrono::steady_clock::now()));
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    const bool ready = c.gdn.size() == z.gdn;   // (a pooled checkpoint's pages are in; a fresh vector faults them all)
    const auto r0 = tick();
    const long rf0 = atr ? conversation_trace::thread_minflt() : 0;
    c.dev_tag = 0;   // clear any stale VRAM slot tag from recycled checkpoint storage before save
    const size_t ple_bytes = ss.ple_hist ? z.ple : 0;
    const size_t tail_bytes = layers * z.tail;
    const size_t dead_bytes = layers * z.dead;
    const size_t bpos_bytes = layers * z.block_pos;
    if (c.gdn.size() != z.gdn) c.gdn.resize(z.gdn);
    if (c.ple.size() != ple_bytes) c.ple.resize(ple_bytes);
    if (c.tails.size() != tail_bytes) c.tails.resize(tail_bytes);
    if (c.dead.size() != dead_bytes) c.dead.resize(dead_bytes);
    if (c.block_pos.size() != bpos_bytes) c.block_pos.resize(bpos_bytes);
    if (atr) std::fprintf(stderr, "strata parktrace: save vectors %s, resize %.2f ms, %ld faults, gdn %zu MB at %p (%s)\n", ready ? "ready" : "fresh",
        elapsed_ms(r0, std::chrono::steady_clock::now()),
        conversation_trace::thread_minflt() - rf0, c.gdn.size() >> 20, (const void*) c.gdn.data(), conversation_trace::where(c.gdn.data()));
    if (ckpt_async_on() && c.gdn.size() >= ((size_t) 1 << 20)) {
        CkptAsync& a = ckpt_async();
        // #6075: one owner from here to the launch.  The staging buffer, its pinned twin, the stream and the VRAM slots
        // are one set for the process, and a layer split saves its stages' parts on several threads: a save that resized
        // or refilled the set between its join and its launch freed or overwrote what another stage's copy was about to
        // read ("invalid resource handle", then a crash).  Under the lock the copy in flight lands first, then the set
        // is resized, filled and handed to the new copy; the background copy itself takes no lock.
        std::lock_guard<std::mutex> lk(a.mu);
        join_locked(a, nullptr);
        ckpt_test_point(1);
        int dev = 0;
        const bool have_dev = cudaGetDevice(&dev) == cudaSuccess;
        if (!have_dev) (void) cudaGetLastError();
        if (have_dev && a.stage != nullptr && (a.cap < c.gdn.size() || a.dev != dev)) {
            const int cur = dev;
            (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host);
            if (a.stream) (void) cudaStreamDestroy(a.stream);
            for (auto& event : a.done) {
                if (event) (void) cudaEventDestroy(event);
                event = nullptr;
            }
            (void) cudaSetDevice(cur);
            a.stage = a.host = nullptr; a.stream = nullptr; a.cap = 0;
        }
        if (have_dev && a.stage == nullptr) {
            constexpr unsigned event_flags = cudaEventDisableTiming | cudaEventBlockingSync;
            if (cudaMalloc(&a.stage, c.gdn.size()) == cudaSuccess &&
                cudaMallocHost(&a.host, checkpoint_dma_pinned_bytes(c.gdn.size())) == cudaSuccess &&
                cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&a.done[0], event_flags) == cudaSuccess &&
                cudaEventCreateWithFlags(&a.done[1], event_flags) == cudaSuccess) {
                a.cap = c.gdn.size(); a.dev = dev;
            } else {
                if (a.stage) (void) cudaFree(a.stage);
                if (a.host) (void) cudaFreeHost(a.host);
                if (a.stream) (void) cudaStreamDestroy(a.stream);
                for (auto& event : a.done) {
                    if (event) (void) cudaEventDestroy(event);
                    event = nullptr;
                }
                a.stage = a.host = nullptr; a.stream = nullptr; a.cap = 0;
            }
        }
        (void) cudaGetLastError();
        const auto q0 = tick();
        VramSlot* slot = (have_dev && vram_slots_n() > 0) ? vram_slot_for(c.gdn.size(), dev) : nullptr;
        if (slot != nullptr) slot->tag = 0;   // (being rewritten)
        void* dsrc = slot != nullptr ? slot->p : a.stage;
        c.dev_tag = 0;
        // (a VRAM slot without the pinned buffer and stream - their allocation failed - has nowhere to copy to: plain copy)
        if (have_dev && dsrc != nullptr && a.host != nullptr && a.stream != nullptr &&
            copy(dsrc, ss.gdn_state, c.gdn.size(), error)) {   // device to device: fast
            const auto q1 = tick();
            if (slot != nullptr) {
                VramSlots& v = vram_slots();
                slot->tag = c.dev_tag = ++v.next_tag;
                slot->used = ++v.clock;
            }
            uint8_t* dst = c.gdn.data();
            const size_t n = c.gdn.size();
            void* host = a.host;
            const uint8_t* stage = (const uint8_t*) dsrc;
            cudaStream_t st = a.stream;
            if (atr) std::fprintf(stderr, "strata parktrace: async ckpt d2d %.2f ms\n", elapsed_ms(q0, q1));
            ckpt_test_point(3);
            // the DMA in 4 MiB pieces, one in flight: a D2H copy queues behind the one before it on the copy engine, and
            // the decode's own small reads would otherwise wait for the whole 100+ MB at the link's ~1.6 GB/s
            try {
                a.dst.store(dst,std::memory_order_release);
                const std::array<cudaEvent_t, 2> done{a.done[0], a.done[1]};
                a.pending = std::async(std::launch::async, [dst, host, stage, n, st, dev, done] {
                    conversation_detail::background_thread_placement();
                    cudaError_t e = cudaSetDevice(dev);
                    ckpt_test_point(2);
                    if (e != cudaSuccess) return e;
                    const bool ok = checkpoint_dma_ring_fill(dst, static_cast<uint8_t*>(host), n,
                        [&](size_t slot, uint8_t* bounce, size_t off, size_t bytes) {
                            e = cudaMemcpyAsync(bounce, stage + off, bytes, cudaMemcpyDeviceToHost, st);
                            if (e == cudaSuccess) e = cudaEventRecord(done[slot], st);
                            return e == cudaSuccess;
                        },
                        [&](size_t slot) {
                            e = cudaEventSynchronize(done[slot]);
                            return e == cudaSuccess;
                        });
                    if (!ok) (void) cudaStreamSynchronize(st);
                    return e;
                });
                c.gdn_completion=&conversation_checkpoint_join;
                staged = true;
            } catch (const std::exception&) {
                a.dst.store(nullptr,std::memory_order_release);
                if (slot != nullptr) { slot->tag = 0; c.dev_tag = 0; }
                staged = false;
            }
        }
    }
    if (!staged) {
        error.clear();
        if (!copy(c.gdn.data(), ss.gdn_state, c.gdn.size(), error)) return false;
    }
    const auto s0 = tick();
    const bool ok = [&] {
        if (ple_bytes == 0 && tail_bytes == 0 && dead_bytes == 0 && bpos_bytes == 0) return true;
        // STRATA_CKPT_GATHER=1: the small vectors through one device gather and one copy (else one copy each)
        if (ckpt_gather_on()) {
            const int r = ckpt_gather_small(c, ss, z, layers, error);
            if (r != 0) return r > 0;
        }
        // Queue all small D2H copies on the private stream and sync once to avoid 1 + 3 * layers stream stalls.
        PrivateStreamGuard sguard;
        auto scopy = [&](void* dst, const void* src, size_t bytes) {
            if (!bytes) return true;
            sguard.armed = true;
            return copy(dst, src, bytes, error, true);
        };
        if (!scopy(c.ple.data(), ss.ple_hist, c.ple.size())) return false;
        for (size_t j = 0; z.block_pos && j < layers; ++j) {
            const auto& st = owned(ss, j);
            if (!scopy(c.tails.data() + j * z.tail, st.idx_tail, z.tail) ||
                !scopy(c.dead.data() + j * z.dead, st.idx_dead, z.dead) ||
                !scopy(c.block_pos.data() + j * z.block_pos, st.idx_block_pos, z.block_pos)) return false;
        }
        if (!sguard.armed) return true;
        sguard.armed = false;
        return sync_private_stream(error);
    }();
    if (atr) std::fprintf(stderr, "strata parktrace: save small copies %.2f ms\n",
        elapsed_ms(s0, std::chrono::steady_clock::now()));
    if (!ok) {
        if (staged) {
            // Ensure background GDN DMA completes before returning failure so caller never frees c.gdn while in flight.
            conversation_checkpoint_join(c.gdn.data());
            c.gdn_completion=nullptr;
            staged = false;
        }
        c.dev_tag = 0;
    }
    return ok;
}
}  // namespace

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
    bool staged = false;
    return checkpoint_save(c, ss, g, error, staged);
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error) || !checkpoint_payload(c, ss, z, error)) return false;
    if (!sync(error)) return false;   // the copies below no longer ride the legacy stream's implicit ordering
    bool from_slot = false;
    if (c.dev_tag != 0 && !c.gdn.empty()) {
        // STRATA_CKPT_VRAM_SLOTS (#6075): looked up and read under the lock a save holds while it takes or refills a slot
        CkptAsync& a = ckpt_async();
        std::lock_guard<std::mutex> lk(a.mu);
        int dev = 0;
        const bool have_dev = cudaGetDevice(&dev) == cudaSuccess;
        if (!have_dev) (void) cudaGetLastError();
        if (have_dev) for (VramSlot& x : vram_slots().s)
            if (x.tag == c.dev_tag && x.dev == dev && x.n == c.gdn.size()) {
                x.used = ++vram_slots().clock;
                if (!copy(ss.gdn_state, x.p, c.gdn.size(), error)) return false;
                from_slot = true;
                break;
            }
    }
    // Queue all host->device checkpoint copies on the private non-blocking stream and synchronize once at the end
    // (avoids 1 + 4 * layers redundant per-copy stream syncs; guard ensures queued reads finish on early error exit).
    PrivateStreamGuard qguard;
    auto qcopy = [&](void* dst, const void* src, size_t bytes) {
        if (!bytes) return true;
        qguard.armed = true;
        return copy(dst, src, bytes, error, true);
    };
    if (!from_slot) {
        c.wait_gdn();
        if (!qcopy(ss.gdn_state, c.gdn.data(), c.gdn.size())) return false;
    }
    if (!qcopy(ss.ple_hist, c.ple.data(), c.ple.size())) return false;
    const size_t pooled_row = !z.block_pos || c.ids.empty() ? 0 : c.ids.size() / strata::kernels::qsa_real_shapes().idx_block;
    const bool dead_d2d=::strata::platform::env_bool("STRATA_CKPT_DEAD_D2D",false);
    for (size_t j = 0; z.block_pos && j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        if (!qcopy(st.idx_tail, c.tails.data() + j * z.tail, z.tail) ||
            !qcopy(st.idx_dead, c.dead.data() + j * z.dead, z.dead) ||
            !qcopy(st.idx_block_pos, c.block_pos.data() + j * z.block_pos, z.block_pos)) return false;
        if (!c.ids.empty() && !qcopy(st.idx_pooled + pooled_row * g.idx_key_dim,
            dead_d2d?static_cast<const void*>(st.idx_dead):static_cast<const void*>(c.dead.data()+j*z.dead),z.dead))
            return false;
    }
    set_ple_prev_from_ids(ss, c.ids);
    if (!qguard.armed) return true;
    qguard.armed = false;
    return sync_private_stream(error);
}

bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued) {
    // conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) without the host image, for two
    // sessions carved alike on the same device (a stage's own session and its batch slots): the same bytes into
    // the same places, through copy() like the restore (the private non-blocking stream, complete on return unless
    // `queued`: then the caller synchronizes the device).
    ConversationStateSizes zf, zt;
    if (!checkpoint_targets(from, g, ids.size(), zf, error) || !checkpoint_targets(to, g, ids.size(), zt, error))
        return false;
    if (zf.gdn != zt.gdn || zf.tail != zt.tail || zf.dead != zt.dead || zf.block_pos != zt.block_pos ||
        owned_qsa(from) != owned_qsa(to) || from.qsa_ord0 != to.qsa_ord0 ||
        from.layer_lo != to.layer_lo || from.layer_hi != to.layer_hi || (from.ple_hist != nullptr) != (to.ple_hist != nullptr))
        return fail(error, "direct copy between differently carved sessions");
    if (&from == &to) {
        set_ple_prev_from_ids(to, ids);
        return true;
    }
    PrivateStreamGuard cguard;
    auto acopy = [&](void* dst, const void* src, size_t bytes) {
        if (!bytes || dst == src) return true;
        cguard.armed = true;
        return copy(dst, src, bytes, error, true);
    };
    if (!acopy(to.gdn_state, from.gdn_state, zf.gdn) ||
        !acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
    const size_t pooled_row = !zf.block_pos || ids.empty() ? 0 : ids.size() / strata::kernels::qsa_real_shapes().idx_block;
    for (size_t j = 0; zf.block_pos && j < owned_qsa(from); ++j) {
        const auto& a = owned(from, j);
        const auto& b = owned(to, j);
        if (!acopy(b.idx_tail, a.idx_tail, zf.tail) || !acopy(b.idx_dead, a.idx_dead, zf.dead) ||
            !acopy(b.idx_block_pos, a.idx_block_pos, zf.block_pos)) return false;
        if (!ids.empty() && !acopy(b.idx_pooled + pooled_row * g.idx_key_dim, a.idx_dead, zf.dead)) return false;
    }
    set_ple_prev_from_ids(to, ids);
    if (!cguard.armed) return true;
    cguard.armed = false;
    return queued || sync_private_stream(error);
}

#include "conversation_state_snapshot.inl"

} // namespace strata::core
