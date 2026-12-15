// Included by engine/src/core/layer.cpp inside namespace strata::core.
// Wave 2 Lane 6: persistent reusable non-blocking KV growth stream (eliminates per-grow stream create/destroy stalls),
// unified RX 7800 XT VRAM cap & 0-SSD spill preflight, MALL-aligned default hot window under STRATA_GFX11_KV_BANDWIDTH_OPT.
// ================================ the QSA mixer ================================
namespace {
using strata::kernels::QsaIndexerBuffers;
using strata::kernels::QsaShapes;
// `qsa_shapes(g)` (layout.hpp): the geometry the QSA kernels want, every field from the model's geometry
uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }
/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {
    uint8_t* p;
    uint64_t used = 0;
    template <typename T>
    T* take(uint64_t count) {
        T* r = (T*) (p + used);
        used = align_up16(used + count * sizeof(T));
        return r;
    }
    uint8_t* take_bytes(uint64_t n) {
        uint8_t* r = p + used;
        used = align_up16(used + n);
        return r;
    }
};
// `TPR` and `gemv_quantized` live in the FIRST anonymous namespace, above, because `gdn_layer` needs the
// dispatch too and the two must not be able to drift.
}  // namespace

namespace {

inline long kv_strtol_env(const char* name, long fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v && *end == '\0') ? parsed : fallback;
}

inline long long kv_strtoll_env(const char* name, long long fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    return (end != v && *end == '\0') ? parsed : fallback;
}

// Lock-free per-device gfx1101 Wave32 detection cache (0=unknown, 1=other, 2=gfx1101 Wave32).
inline bool kv_is_gfx1101_wave32_device() noexcept {
    static std::atomic<int> dev_state[64]{};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = dev_state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        bool ok = false;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            ok = (prop.warpSize == 32 && std::strstr(prop.gcnArchName, "gfx1101") != nullptr);
        } else {
            (void) cudaGetLastError();
        }
#endif
        st = ok ? 2 : 1;
        dev_state[dev].store(st, std::memory_order_release);
    }
    return st == 2;
}

// STRATA_GFX11_KV_BANDWIDTH_OPT: default ON on gfx1101 Wave32, OFF elsewhere unless explicitly > 0.
// Lock-free std::atomic device cache + dynamic std::strtol parsing (never static const getenv / atoi).
inline bool kv_gfx11_bandwidth_opt_enabled() noexcept {
    const long env = kv_strtol_env("STRATA_GFX11_KV_BANDWIDTH_OPT", -1L);
    if (env == 0L) return false;
    if (env > 0L) return true;
    return kv_is_gfx1101_wave32_device();
}

// Unified RX 7800 XT VRAM cap in bytes (enforces 0-SSD unintended spill invariant).
// Precedence: min of active UnifiedMemoryBudget vram_safe_cap_bytes, HIP headless cap (15,872 MiB or
// STRATA_HIP_SAFE_CAP_MIB), and explicit STRATA_VRAM_CAP_MIB if set.
inline uint64_t kv_effective_vram_cap_bytes() noexcept {
    uint64_t cap = 0ull;
    auto take_min = [&](uint64_t v) noexcept {
        if (v > 0ull && (cap == 0ull || v < cap)) cap = v;
    };
    if (strata::core::pin_budget_unified_plan_active()) {
        take_min(strata::core::pin_budget_unified_vram_cap_bytes());
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    take_min(strata::core::pin_budget_hip_safe_cap_bytes());
#endif
    const long explicit_mib = kv_strtol_env("STRATA_VRAM_CAP_MIB", 0L);
    if (explicit_mib > 0L && explicit_mib <= 1048576L) {
        take_min(static_cast<uint64_t>(explicit_mib) << 20);
    }
    return cap;
}

struct KvInitStream {
    cudaStream_t s = nullptr;
    KvInitStream() {
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            s = nullptr;
        }
    }
    ~KvInitStream() {
        if (s != nullptr) (void) cudaStreamDestroy(s);
    }
    bool sync() const {
        if (s != nullptr) return cudaStreamSynchronize(s) == cudaSuccess;
        return cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
};

// Persistent non-blocking stream reused across qsa_kv_elastic_grow() calls so elastic KV growth
// never pays driver-level stream create/destroy serialization stalls on each context step.
struct KvGrowStreamCache {
    std::mutex mu;
    cudaStream_t stream = nullptr;
    int device = -1;

    cudaStream_t acquire_locked() noexcept {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (stream != nullptr && device != cur_dev) {
            (void) cudaStreamDestroy(stream);
            (void) cudaGetLastError();
            stream = nullptr;
            device = -1;
        }
        if (stream == nullptr) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) {
                device = cur_dev;
            } else {
                (void) cudaGetLastError();
                stream = nullptr;
                device = -1;
            }
        }
        return stream;
    }

    ~KvGrowStreamCache() {
        if (stream != nullptr) {
            (void) cudaStreamDestroy(stream);
            (void) cudaGetLastError();
            stream = nullptr;
        }
    }
};

inline KvGrowStreamCache& kv_grow_stream_cache() {
    static KvGrowStreamCache cache;
    return cache;
}

// KV streaming (docs/kv-streaming-design.md): 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
int64_t g_kv_cold_prompt = 0;
uint64_t g_kv_host_bytes = 0;

// The KV host copy: pinned and device-mapped. cudaHostAlloc is the default, with mmap + cudaHostRegister
// as fallback (or first when STRATA_KV_HOST_REGISTER=1 or /dev/dxg is present).
// Enforces UnifiedMemoryBudget pinned DDR5 ceiling when active (0-SSD unintended spill invariant).
uint8_t* kv_host_alloc(uint64_t bytes, bool* via_register_out = nullptr) {
    if (via_register_out) *via_register_out = false;
    if (bytes == 0 || bytes > (uint64_t) std::numeric_limits<size_t>::max()) return nullptr;
    if (!strata::core::pin_budget_try_charge_unified(bytes)) {
        std::fprintf(stderr, "strata: KV streaming: host pin request (%.2f MiB) refused by unified DDR5 budget "
                             "(0-SSD unintended spill invariant)\n",
                     (double) bytes / 1048576.0);
        return nullptr;
    }
    auto host_alloc = [](uint64_t n) -> uint8_t* {
        uint8_t* h = nullptr;
        if (strata::core::host_alloc_guarded((void**) &h, n, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) return h;
        (void) cudaGetLastError();
        return nullptr;
    };
    static const bool has_dxg = [] {
        std::error_code ec;
        return std::filesystem::exists("/dev/dxg", ec);
    }();
    const long reg_env = kv_strtol_env("STRATA_KV_HOST_REGISTER", -1L);
    const bool register_first = (reg_env == 0L || reg_env == 1L) ? (reg_env == 1L) : has_dxg;
    auto register_anon = [](uint64_t n) -> uint8_t* {
#ifndef _WIN32
        void* m = mmap(nullptr, (size_t) n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
        if (n >= (2ULL << 20)) (void) madvise(m, (size_t) n, MADV_HUGEPAGE);
#endif
        if (cudaHostRegister(m, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            munmap(m, (size_t) n);
            return nullptr;
        }
        static bool said = false;
        if (!said) {
            std::fprintf(stderr, "strata: KV streaming: the host copy is pinned with host register\n");
            said = true;
        }
        return (uint8_t*) m;
#else
        (void) n;
        return nullptr;
#endif
    };
    if (register_first) {
        if (uint8_t* m = register_anon(bytes)) { if (via_register_out) *via_register_out = true; return m; }
        if (uint8_t* h = host_alloc(bytes)) return h;
        strata::core::pin_budget_release_unified(bytes);
        return nullptr;
    }
    if (uint8_t* h = host_alloc(bytes)) return h;
    if (uint8_t* m = register_anon(bytes)) { if (via_register_out) *via_register_out = true; return m; }
    strata::core::pin_budget_release_unified(bytes);
    return nullptr;
}

void kv_host_free(uint8_t* h, uint64_t bytes, bool via_register) {
    if (h == nullptr) return;
    if (via_register) {
#ifndef _WIN32
        (void) cudaHostUnregister(h);
        (void) cudaGetLastError();
        munmap(h, (size_t) bytes);
#else
        (void) bytes;
#endif
    } else {
        (void) cudaFreeHost(h);
        (void) cudaGetLastError();
    }
    strata::core::pin_budget_release_unified(bytes);
}

// ---- the elastic K/V (--kv-grow): one VMM range per state, each pool array at a chunk boundary in it
bool g_kv_elastic = false;
int64_t g_kv_elastic_init = 16384;
#include "layer_qsa_kv_grow.inl"
std::vector<std::unique_ptr<ElasticPool>> g_pools;
}  // namespace

void qsa_set_kv_elastic(bool enabled, int64_t init_cells) {
    g_kv_elastic = enabled && strata::core::vmm_available();
    if (init_cells > 0) {
        const int64_t aligned = strata::core::kv_elastic_target(init_cells, 64);
        g_kv_elastic_init = aligned > 0 ? aligned : init_cells;
    }
}
bool qsa_kv_elastic() { return g_kv_elastic; }
int64_t qsa_kv_elastic_cells() {
    int64_t cells = std::numeric_limits<int64_t>::max();
    for (const auto& p : g_pools) cells = std::min<int64_t>(cells, pool_slots_mapped(*p) * p->page_size);
    return cells;
}
int64_t qsa_kv_elastic_need(int64_t cells) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    int64_t n = 0;
    for (const auto& p : g_pools) {
        n += pool_need_chunks(*p, cells);
    }
    return n;
}
bool qsa_kv_elastic_grow(int64_t cells, const std::function<strata::core::VmmChunk()>& take) {
    if (g_pools.empty()) return true;
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return false;
    // Fast-path: zero stream acquisition, zero VMM map, and zero sync when target cells are already resident.
    const int64_t need = qsa_kv_elastic_need(cells);
    if (need <= 0) return true;
    // Unified RX 7800 XT VRAM cap preflight (0-SSD unintended spill invariant):
    // Fail closed BEFORE mapping any chunk across g_pools to avoid partial-map churn or spill.
    const uint64_t vram_cap = kv_effective_vram_cap_bytes();
    uint64_t cur_mapped = qsa_kv_elastic_mapped_bytes();
    if (vram_cap > 0ull) {
        const uint64_t u_need = static_cast<uint64_t>(need);
        if (cur_mapped > vram_cap || u_need > (vram_cap - cur_mapped) / G) {
            std::fprintf(stderr, "strata: elastic K/V grow (%lld cells, +%lld chunks) refused: would exceed unified "
                                 "VRAM cap (%.2f MiB mapped / %.2f MiB cap, 0-SSD invariant)\n",
                         (long long) cells, (long long) need,
                         (double) cur_mapped / 1048576.0, (double) vram_cap / 1048576.0);
            return false;
        }
    }
    auto& cache = kv_grow_stream_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    const cudaStream_t s = cache.acquire_locked();
    for (auto& p : g_pools) {
        const int64_t p_need = pool_need_chunks(*p, cells);
        if (p_need <= 0) continue;
        if (!pool_grow_capped(*p, cells, take, s, cur_mapped, vram_cap)) return false;
        cur_mapped += static_cast<uint64_t>(p_need) * G;
    }
    return cudaStreamSynchronize(s) == cudaSuccess;
}
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(strata::core::VmmChunk)>& give) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    int64_t n = 0;
    for (auto& p : g_pools) {
        const int64_t slots = pool_slots(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = (int64_t) (p->off[a] / G), c1 = c0 + pool_chunks(*p, a, slots);
            const int64_t end = a + 1 < p->off.size() ? (int64_t) (p->off[a + 1] / G) : p->range.chunks();
            for (int64_t c = c1; c < end; ++c)
                if (const strata::core::VmmChunk h = p->range.unmap(c)) { give(h); ++n; }
        }
    }
    return n;
}
uint64_t qsa_kv_elastic_mapped_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.mapped_count() * strata::core::vmm_granularity();
    return n;
}
uint64_t qsa_kv_elastic_full_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.chunks() * strata::core::vmm_granularity();
    return n;
}
namespace {

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, int64_t ring_cells) {
    KvPlan p;
    if (s.page_size <= 0 || s.idx_block <= 0 || max_cells <= 0) return p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (g_kv_resident <= 0 || ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    // A/B only: STRATA_KV_RING_OFF keeps the drafter fully resident, STRATA_KV_MAIN_OFF the main layers
    if (ring_cells > 0 ? (std::getenv("STRATA_KV_RING_OFF") != nullptr)
                       : (std::getenv("STRATA_KV_MAIN_OFF") != nullptr))
        return p;
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 2; p.slots = r; p.pooled_rows = 2; }   // the drafter has no indexer
    } else {
        // kv_stream.cu resolve_kernel requires n_slots >= 1024 (RT = 1024); enforce floor before entering streamed mode.
        const int64_t r = std::max<int64_t>(
            1024, (std::max(g_kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size);
        if (r < p.pages) { p.mode = 1; p.slots = r; }
    }
    return p;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool hybrid, bool int8) {
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (g_kv_q4) return (uint64_t) pages * s.page_size * strata::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * strata::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
}  // namespace

void qsa_set_kv_resident(int64_t cells) { g_kv_resident = cells > 0 ? cells : 0; }
void qsa_set_kv_cold_prompt(int64_t cells) { g_kv_cold_prompt = cells; }
int64_t qsa_kv_resident() { return g_kv_resident; }
// The least KV window a streamed session keeps in VRAM (cells): 4096. STRATA_KV_RESIDENT_MIN=N overrides.
int64_t qsa_kv_resident_min() {
    const long long n = kv_strtoll_env("STRATA_KV_RESIDENT_MIN", 0LL);
    return n >= 1024LL ? (int64_t) n : (int64_t) 4096;
}
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    uint64_t n = 0;
    if (!(g_kv_elastic && p.mode == 0))   // the elastic K/V's pools are in their own VMM range
        n += kv_pool_bytes(s, p.slots, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    n += (uint64_t) p.pages * 4;                                               // page_table
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;                         // tail
    n += (uint64_t) s.idx_dim * 4;                                             // dead
    n += (uint64_t) p.pooled_rows * s.idx_dim * 4;                             // pooled
    n += 16;                                                                   // block_pos
    if (with_rope) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;          // cos + sin tables
    n += strata::kernels::QsaTokenLayout(s.n_head).words * sizeof(int32_t) + 16; // token input + status
    return align_up16(n) + 256;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    KvInitStream init_stream;
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the globals toggled to INT8 -
    // mtp.cpp). A streamed one keeps its host copy in the same three runs (kv_stream.cu, kKvHybrid).
    if (g_kv_hybrid && ring_cells <= 0) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || ((st.kv_int8 || st.kv_hybrid) && g_kv_int8_rot);   // K8V4 rotates V always; K/Q opt-in via STRATA_KV_ROT=1
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    st.kv_elastic = -1;
    bool elastic_pushed = false;
    bool host_via_register = false;
    uint64_t host_bytes_added = 0;
    auto rollback_init = [&]() {
        st.host_step = nullptr;  // interior pointer into host_pos
        if (st.host_pos != nullptr) { (void) cudaFreeHost(st.host_pos); st.host_pos = nullptr; }
        if (st.host_cpu_base != nullptr) {
            kv_host_free(st.host_cpu_base, host_bytes_added, host_via_register);
            if (g_kv_host_bytes >= host_bytes_added) g_kv_host_bytes -= host_bytes_added;
            st.host_cpu_base = nullptr;
            st.host_device_base = nullptr;
            st.host_allocation_bytes = 0;
            st.host = strata::kernels::KvHostPools{};
        }
        if (elastic_pushed && !g_pools.empty()) {
#if defined(STRATA_USE_HIP)
            (void) init_stream.sync();  // a later host allocation can fail with pool fills still queued
#endif
            g_pools.pop_back();
            st.kv_elastic = -1;
        }
        (void) cudaGetLastError();
    };
    if (g_kv_elastic && p.mode == 0) {
        // the elastic K/V: each array at a chunk boundary of the state's own range, the first cells mapped
        const uint64_t slot_rows = (uint64_t) s.n_head_kv * s.page_size;
        const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        auto pool = std::make_unique<ElasticPool>();
        if (st.kv_hybrid) pool->per_slot = {slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * q4_row};
        else if (st.kv_q4) pool->per_slot = {slot_rows * q4_row, slot_rows * q4_row};
        else if (st.kv_int8) pool->per_slot = {slot_rows * s.head_dim, slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * scale_row};
        else pool->per_slot = {slot_rows * s.head_dim * 2, slot_rows * s.head_dim * 2};
        const uint64_t G = strata::core::vmm_granularity();
        pool->off.reserve(pool->per_slot.size());
        uint64_t at = 0;
        for (const uint64_t b : pool->per_slot) {
            pool->off.push_back(at);
            at += ((uint64_t) p.slots * b + G - 1) / G * G;
        }
        pool->n_slots = p.slots;
        pool->page_size = s.page_size;
        const uint64_t vram_cap = kv_effective_vram_cap_bytes();
        const uint64_t cur_mapped = qsa_kv_elastic_mapped_bytes();
        if (!pool->range.reserve(at) ||
            !pool_grow_capped(*pool, g_kv_elastic_init, [] { return (strata::core::VmmChunk) 0; }, init_stream.s,
                              cur_mapped, vram_cap)) {
            std::fprintf(stderr, "strata: the elastic K/V could not reserve or map its pools within VRAM cap\n");
            return 0;
        }
        uint8_t* b = pool->range.base();
        const uint64_t* o = pool->off.data();
        if (st.kv_hybrid) { st.k_q = (int8_t*) (b + o[0]); st.k_scale = (uint16_t*) (b + o[1]); st.v_q4 = b + o[2]; }
        else if (st.kv_q4) { st.k_q4 = b + o[0]; st.v_q4 = b + o[1]; }
        else if (st.kv_int8) {
            st.k_q = (int8_t*) (b + o[0]);
            st.v_q = (int8_t*) (b + o[1]);
            st.k_scale = (uint16_t*) (b + o[2]);
            st.v_scale = (uint16_t*) (b + o[3]);
        } else { st.k_pool = (uint16_t*) (b + o[0]); st.v_pool = (uint16_t*) (b + o[1]); }
        st.kv_elastic = (int32_t) g_pools.size();
        g_pools.push_back(std::move(pool));
        elastic_pushed = true;
    } else if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {   // st, not the global: the drafter's ring is INT8 under --kv k8v4 too
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        st.v_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    st.page_table = c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = strata::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        if (st.kv_int8) {
            const char* env_recent = std::getenv("STRATA_KV_HOT_RECENT");
            const char* env_sink = std::getenv("STRATA_KV_HOT_SINK");
            if (env_recent != nullptr && env_recent[0] != '\0') {
                st.map.hot = strata::kernels::kv_hot_config(env_recent, env_sink);
            } else if (kv_gfx11_bandwidth_opt_enabled()) {
                // MALL-aligned Hot INT8 + Cold Q4_64 window (<= 52 MiB safe budget of 64 MiB MALL).
                const auto plan = strata::kernels::plan_mall_tiered_kv_placement(
                    max_cells, strata::kernels::kQsaDefaultLayers,
                    (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
                st.map.hot = plan.hot_cfg;
            }
        }
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) strata::kernels::kKvCtlInts);
    }
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = p.pooled_rows;
    const uint64_t idx_pooled_begin = c.used;
    st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
    st.idx_pooled_allocation = st.idx_pooled;
    st.idx_pooled_allocation_bytes = (size_t) (c.used - idx_pooled_begin);
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    const strata::kernels::QsaTokenLayout token(s.n_head);
    st.pos_dev = c.take<int32_t>(token.words);
    st.step = st.pos_dev + token.step_offset;
    st.attention_status = c.take<int32_t>(1);
    st.host_step = nullptr;
    st.host_pos = nullptr;
    if (strata::core::host_alloc_guarded((void**) &st.host_pos, (token.words + 1) * sizeof(int32_t),
                                         cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        rollback_init();
        return 0;
    }
    // Initialize padding once. Replays update only the active fields.
    std::memset(st.host_pos, 0, (token.words + 1) * sizeof(int32_t));
    st.host_step = st.host_pos + token.step_offset;
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    st.host = strata::kernels::KvHostPools{};
    st.host_cpu_base = nullptr;
    st.host_device_base = nullptr;
    st.host_allocation_bytes = 0;
    if (p.mode != 0) {
        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;
        // Allocate the final packed image directly; host aliases embedded in graphs never move.
        if (p.mode == 1 && st.kv_int8 && g_kv_cold_prompt > 0 && g_kv_cold_prompt <= max_cells &&
            s.n_head_kv == 2 && s.head_dim == 256 && s.page_size == 4 && !strata::kernels::kv_fp8_enabled())
            st.host.cold = strata::kernels::kv_cold_span(g_kv_cold_prompt, st.map.hot);
        const uint64_t saved = st.host.cold.saved_per_pool();
        const uint64_t bytes = (uint64_t) pages * strata::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4 * 256 - 2 * saved;
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if ((h = kv_host_alloc(bytes, &host_via_register)) == nullptr ||
            cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            if (h != nullptr) kv_host_free(h, bytes, host_via_register);
            // both cudaHostRegister and cudaHostAlloc were refused (kv_host_alloc): usually not enough free RAM
            if (p.mode == 1) std::fprintf(stderr, "strata: KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far): RAM or the driver refused to pin it - lower the context, "
                                 "or run without --kv-resident\n", (double) bytes / 1073741824.0,
                                 (double) g_kv_host_bytes / 1073741824.0);
            rollback_init();
            return 0;
        }
        if (saved) std::fprintf(stderr, "strata: KV cold Q4_64: %llu bytes saved in this host layer, %llu bytes pinned\n",
                                (unsigned long long) (2 * saved), (unsigned long long) bytes);
        g_kv_host_bytes += bytes;
        host_bytes_added = bytes;
        st.host_cpu_base = h;
        st.host_device_base = d;
        st.host_allocation_bytes = (size_t) bytes;
        Cursor hc{d};
        if (st.kv_hybrid) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_q4) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_int8) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim - saved);
            st.host.v_q = hc.take<int8_t>(hrows * s.head_dim - saved);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
            st.host.v_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
        }
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once asynchronously on init_stream.
    // Stage cos/sin and identity page_table in a single temporary pinned buffer (falling back to pageable vectors
    // if the pin budget declines) so init_stream transfers run as true async SDMA copies.
    const size_t rope_elems = share_rope == nullptr ? (size_t) max_cells * (size_t) (s.n_rot / 2) : 0u;
    const size_t rope_bytes = rope_elems * sizeof(float);
    const size_t tab_bytes = p.mode == 0 ? (size_t) pages * sizeof(int32_t) : 0u;
    const size_t stage_bytes = align_up16(rope_bytes) + align_up16(rope_bytes) + tab_bytes;
    void* pinned_stage = nullptr;
    if (stage_bytes > 0u) {
        if (strata::core::host_alloc_guarded(&pinned_stage, stage_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            pinned_stage = nullptr;
        }
    }
    auto release_stage = [&]() {
        if (pinned_stage != nullptr) {
            (void) cudaFreeHost(pinned_stage);
            pinned_stage = nullptr;
        }
    };
    std::vector<float> hc, hs;
    std::vector<int32_t> tab;
    if (share_rope == nullptr) {
        float* hc_ptr = nullptr;
        float* hs_ptr = nullptr;
        if (pinned_stage != nullptr) {
            auto* sb = static_cast<uint8_t*>(pinned_stage);
            hc_ptr = reinterpret_cast<float*>(sb);
            hs_ptr = reinterpret_cast<float*>(sb + align_up16(rope_bytes));
        } else {
            hc.resize(rope_elems);
            hs.resize(rope_elems);
            hc_ptr = hc.data();
            hs_ptr = hs.data();
        }
        const auto rscale = strata::kernels::rope_scaling();
        strata::kernels::build_rope_table((int) s.n_rot, rscale, (int) max_cells, hc_ptr, hs_ptr);
        if (cudaMemcpyAsync(st.cos_tab, hc_ptr, rope_bytes, cudaMemcpyHostToDevice, init_stream.s) != cudaSuccess ||
            cudaMemcpyAsync(st.sin_tab, hs_ptr, rope_bytes, cudaMemcpyHostToDevice, init_stream.s) != cudaSuccess) {
            (void) init_stream.sync();
            release_stage();
            rollback_init();
            return 0;
        }
        st.owns_rope = true;
        if (s.n_rot == 64)   // the native and prompt-path rope kernels read it (mrope.hpp, STRATA_ROPE_TABLE=1)
            strata::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, rscale);
    }
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants; a streamed state starts with nothing resident, a ring at `block % n_slots`.
    if (p.mode == 0) {
        int32_t* tab_ptr = nullptr;
        if (pinned_stage != nullptr) {
            auto* sb = static_cast<uint8_t*>(pinned_stage);
            tab_ptr = reinterpret_cast<int32_t*>(sb + align_up16(rope_bytes) + align_up16(rope_bytes));
        } else {
            tab.resize((size_t) pages);
            tab_ptr = tab.data();
        }
        for (int64_t i = 0; i < pages; ++i) tab_ptr[(size_t) i] = (int32_t) i;
        if (cudaMemcpyAsync(st.page_table, tab_ptr, tab_bytes, cudaMemcpyHostToDevice, init_stream.s) != cudaSuccess) {
            (void) init_stream.sync();
            release_stage();
            rollback_init();
            return 0;
        }
    } else if (p.mode == 1) {
        strata::kernels::kv_stream_reset(st.map, init_stream.s);
    } else {
        strata::kernels::kv_ring_table(st.page_table, pages, p.slots, init_stream.s);
    }
    const bool synced = init_stream.sync();
    release_stage();
    if (!synced) {
        rollback_init();
        return 0;
    }
    return c.used;
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    // an elastic state zeroes what is mapped (the rest is zeroed when it is mapped)
    const int64_t live_slots = (st.kv_elastic >= 0 && (size_t) st.kv_elastic < g_pools.size())
                                   ? pool_slots_mapped(*g_pools[(size_t) st.kv_elastic])
                                   : st.n_slots;
    const size_t rows = (size_t) live_slots * s.n_head_kv * s.page_size;
    if (st.kv_hybrid) {
        cudaMemsetAsync(st.k_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        cudaMemsetAsync(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_q4) {
        cudaMemsetAsync(st.k_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
        cudaMemsetAsync(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_int8) {
        cudaMemsetAsync(st.k_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.v_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        cudaMemsetAsync(st.v_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
    } else {
        cudaMemsetAsync(st.k_pool, 0, rows * s.head_dim * 2, cs);
        cudaMemsetAsync(st.v_pool, 0, rows * s.head_dim * 2, cs);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, stream);
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_pooled, 0, (size_t) st.idx_pooled_rows * s.idx_dim * 4, cs);
}

strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    strata::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    strata::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    uint64_t n = 0;
    n += (uint64_t) q8k_bytes(g.n_embd);
    n += (uint64_t) (g.n_embd / 32) * 34;                                        // block_q8_0
    n += (uint64_t) g.n_embd * 2;
    n += (uint64_t) g.n_head * 2 * g.head_dim * 4;
    n += (uint64_t) g.n_head * g.head_dim * 4;
    n += (uint64_t) g.n_head_kv * g.head_dim * 4 * 2;
    n += (uint64_t) g.idx_key_dim * 4;
    n += (uint64_t) g.idx_q_heads * g.idx_key_dim * 4;
    n += (uint64_t) max_cells * 4;
    n += (uint64_t) cap * 4;
    n += (uint64_t) cap * g.n_head_kv * g.head_dim * 2 * 2;
    n += (uint64_t) g.n_head * g.head_dim * 4;                                   // attn
    n += (uint64_t) g.n_head * g.head_dim * 2;                                   // attn16
    n += (uint64_t) g.n_head * g.head_dim * 4;                                   // attn32
    n += (uint64_t) q8k_bytes(g.n_head * g.head_dim);                            // attn_q8k
    n += strata::kernels::qsa_decode_attn_scratch_floats(cap, s) * 4 + 16;       // attn_scratch
    return align_up16(n) + 256;
}

uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    Cursor c{(uint8_t*) base};
    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));
    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);
    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);
    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);
    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);
    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);
    b.idx_raw = c.take<float>((uint64_t) g.idx_key_dim);
    b.q_idx = c.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);
    b.cell_scores = c.take<float>((uint64_t) max_cells);
    b.ids = c.take<int32_t>((uint64_t) cap);
    b.k_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);
    b.v_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);
    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);
    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));
    b.attn_scratch = c.take<float>(strata::kernels::qsa_decode_attn_scratch_floats(cap, s));
    return c.used;
}

// ================================ PER-STAGE TIMING, DEBUG ONLY ================================
constexpr int STAGE_SLOTS = 20;

struct StageTimer {
    bool on = false;
    cudaEvent_t a[64][STAGE_SLOTS] = {};
    cudaEvent_t b[64][STAGE_SLOTS] = {};
    const char* names[STAGE_SLOTS] = {};
    int nslots = 0;
};

static StageTimer g_st;

bool stage_timing_enable() {
    if (g_st.on) return true;
    auto cleanup = []() {
        for (int l = 0; l < 64; ++l) {
            for (int s = 0; s < STAGE_SLOTS; ++s) {
                if (g_st.a[l][s]) { (void) cudaEventDestroy(g_st.a[l][s]); g_st.a[l][s] = nullptr; }
                if (g_st.b[l][s]) { (void) cudaEventDestroy(g_st.b[l][s]); g_st.b[l][s] = nullptr; }
            }
        }
        (void) cudaGetLastError();
    };
    for (int l = 0; l < 64; ++l) {
        for (int s = 0; s < STAGE_SLOTS; ++s) {
            if (cudaEventCreate(&g_st.a[l][s]) != cudaSuccess ||
                cudaEventCreate(&g_st.b[l][s]) != cudaSuccess) {
                cleanup();
                return false;
            }
        }
    }
    g_st.on = true;
    return true;
}

void stage_timing_name(int slot, const char* name) {
    if (slot >= 0 && slot < STAGE_SLOTS) {
        g_st.names[slot] = name;
        if (slot + 1 > g_st.nslots) g_st.nslots = slot + 1;
    }
}

void stage_mark_begin(int64_t layer, int slot, void* stream) { st_begin(layer, slot, stream); }
void stage_mark_end(int64_t layer, int slot, void* stream) { st_end(layer, slot, stream); }

static void st_begin(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer >= 0 && layer < 64 && slot >= 0 && slot < STAGE_SLOTS)
        cudaEventRecord(g_st.a[layer][slot], (cudaStream_t) stream);
}

static void st_end(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer >= 0 && layer < 64 && slot >= 0 && slot < STAGE_SLOTS)
        cudaEventRecord(g_st.b[layer][slot], (cudaStream_t) stream);
}

void stage_timing_report(int64_t n_layers) {
    if (!g_st.on || n_layers <= 0) return;
    cudaDeviceSynchronize();
    double tot[STAGE_SLOTS] = {};
    for (int s = 0; s < g_st.nslots; ++s) {
        for (int64_t l = 0; l < n_layers && l < 64; ++l) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g_st.a[l][s], g_st.b[l][s]) == cudaSuccess) tot[s] += (double) ms;
        }
    }
    double sum = 0;
    for (int s = 0; s < g_st.nslots; ++s) sum += tot[s];
    std::fprintf(stderr, "\nper-stage GPU time, summed over %lld layers (one token):\n", (long long) n_layers);
    for (int s = 0; s < g_st.nslots; ++s) {
        std::fprintf(stderr, "  %-22s %8.3f ms/token   %6.3f ms/layer   %5.1f%%\n",
                     g_st.names[s] ? g_st.names[s] : "(unnamed)", tot[s], tot[s] / (double) n_layers,
                     sum > 0 ? 100.0 * tot[s] / sum : 0.0);
    }
    std::fprintf(stderr, "  %-22s %8.3f ms/token\n", "sum of stages", sum);
    std::fprintf(stderr, "\nper-layer, the attention block (ms).  A `*` marks a QSA layer:\n");
    double gdn = 0, qsa = 0;
    int ng = 0, nq = 0;
    for (int64_t l = 0; l < n_layers && l < 64; ++l) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, g_st.a[l][1], g_st.b[l][1]) != cudaSuccess) continue;
        const bool is_qsa = (l % 4) == 3;
        if (is_qsa) { qsa += ms; ++nq; } else { gdn += ms; ++ng; }
        std::fprintf(stderr, "  %s%2lld %7.3f%s", is_qsa ? "*" : " ", (long long) l, (double) ms,
                     ((l + 1) % 8 == 0) ? "\n" : "");
    }
    std::fprintf(stderr, "\n  GDN: %d layers, %.3f ms total, %.4f ms/layer\n", ng, gdn, ng ? gdn / ng : 0.0);
    std::fprintf(stderr, "  QSA: %d layers, %.3f ms total, %.4f ms/layer\n", nq, qsa, nq ? qsa / nq : 0.0);
}
