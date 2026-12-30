// Included by engine/src/core/layer.cpp inside namespace strata::core.
#include "strata/core/hip_ttm_budget.hpp"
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
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) (void) cudaGetLastError();
        return cudaStreamSynchronize(s) == cudaSuccess;
    }
};

inline bool kv_env_flag_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// KV streaming (docs/kv-streaming-design.md): 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
int64_t g_kv_cold_prompt = 0;
uint64_t g_kv_host_bytes = 0;

// The KV host copy: pinned and device-mapped. cudaHostAlloc is the default, with mmap + cudaHostRegister
// as fallback (or first when STRATA_KV_HOST_REGISTER=1 or /dev/dxg is present).
#if defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
// #10733: ROCm libamdhip64 can segfault instead of returning OOM when pinned host KV
// exceeds the Linux AMDGPU TTM page limit (~50% RAM by default). Query ttm.pages_limit
// (falling back to 50% physical RAM) and keep a safe margin before calling hipHostAlloc /
// hipHostRegister so oversized contexts fail cleanly with an actionable OOM message.
static uint64_t hip_linux_ttm_pin_cap_bytes() {
    uint64_t limit = 0;
    if (std::FILE* f = std::fopen("/sys/module/ttm/parameters/pages_limit", "r")) {
        unsigned long long pages = 0;
        if (std::fscanf(f, "%llu", &pages) == 1 && pages > 0 && pages < (1ull << 48)) {
            limit = (uint64_t) pages * 4096ull;
        }
        std::fclose(f);
    }
    if (limit == 0) {
        const long phys_pages = sysconf(_SC_PHYS_PAGES);
        const long page_sz = sysconf(_SC_PAGESIZE);
        if (phys_pages > 0 && page_sz > 0) {
            limit = ((uint64_t) phys_pages * (uint64_t) page_sz) / 2ull;
        }
    }
    if (limit == 0) return 0;
    const uint64_t margin = std::max<uint64_t>(1024ull << 20, limit / 8ull);
    return limit > margin ? (limit - margin) : 0;
}
static std::atomic<uint64_t> g_hip_kv_pinned_bytes{0};
static void hip_linux_ttm_note_unpin(uint64_t n) {
    uint64_t cur = g_hip_kv_pinned_bytes.load(std::memory_order_relaxed);
    while (cur >= n && !g_hip_kv_pinned_bytes.compare_exchange_weak(cur, cur - n, std::memory_order_relaxed)) {}
}
#endif

uint8_t* kv_host_alloc(uint64_t bytes, bool* via_register_out = nullptr) {
    if (via_register_out) *via_register_out = false;
    if (bytes == 0 || bytes > (uint64_t) std::numeric_limits<size_t>::max()) return nullptr;
#if defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
    if (strata::core::amd_combined_pin_cap_enabled()) {
        // X05 (#11266): one shared KV+expert cap; an unreadable cap is never unlimited.
        auto& b = strata::core::amd_pinned_budget();
        b.refresh_cap();
        const auto st = b.status();
        if (st.state != strata::core::PinBudgetState::Ok || st.remaining_bytes < bytes) {
            std::fprintf(stderr,
                         "strata: KV streaming: combined pinned cap %s (cap %.2f GiB, pinned %.2f GiB) refuses %.2f GiB; "
                         "lower --max-context or raise ttm.pages_limit (#11266)\n",
                         st.state == strata::core::PinBudgetState::Unavailable ? "unavailable" : "exhausted",
                         (double) st.cap_bytes / 1073741824.0, (double) st.pinned_bytes / 1073741824.0,
                         (double) bytes / 1073741824.0);
            return nullptr;
        }
    } else {
        const uint64_t cap = hip_linux_ttm_pin_cap_bytes();
        const uint64_t cur = g_hip_kv_pinned_bytes.load(std::memory_order_relaxed);
        if (cap > 0 && (cur >= cap || bytes > cap - cur)) {
            std::fprintf(stderr,
                         "strata: KV streaming: requested %.2f GiB (+ %.2f GiB already pinned) exceeds Linux AMDGPU TTM pin ceiling (%.2f GiB); "
                         "lower --max-context or raise ttm.pages_limit (#10733)\n",
                         (double) bytes / 1073741824.0, (double) cur / 1073741824.0, (double) cap / 1073741824.0);
            return nullptr;
        }
    }
#endif
    auto host_alloc = [](uint64_t n) -> uint8_t* {
        uint8_t* h = nullptr;
        if (strata::core::host_alloc_guarded_owner((void**) &h, n, cudaHostAllocMapped | cudaHostAllocPortable,
                                                   strata::core::PinnedBudget::kOwnerKv) == cudaSuccess) {
#if defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
            g_hip_kv_pinned_bytes.fetch_add(n, std::memory_order_relaxed);
#endif
            return h;
        }
        (void) cudaGetLastError();
        return nullptr;
    };
    static const bool has_dxg = [] {
        std::error_code ec;
        return std::filesystem::exists("/dev/dxg", ec);
    }();
    const bool register_first = [] {
        const char* reg_env = std::getenv("STRATA_KV_HOST_REGISTER");
        return (reg_env != nullptr && (reg_env[0] == '0' || reg_env[0] == '1'))
                   ? (reg_env[0] == '1')
                   : has_dxg;
    }();
    auto register_anon = [](uint64_t n) -> uint8_t* {
#ifndef _WIN32
        void* m = mmap(nullptr, (size_t) n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
        if (n >= (2ULL << 20)) (void) madvise(m, (size_t) n, MADV_HUGEPAGE);
#endif
        const cudaError_t reg_e = strata::core::amd_combined_pin_cap_enabled()
            ? strata::core::pin_register_owner(m, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped,
                                               strata::core::PinnedBudget::kOwnerKv)
            : cudaHostRegister(m, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (reg_e != cudaSuccess) {
            (void) cudaGetLastError();
            munmap(m, (size_t) n);
            return nullptr;
        }
#if defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
        g_hip_kv_pinned_bytes.fetch_add(n, std::memory_order_relaxed);
#endif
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
        return host_alloc(bytes);
    }
    if (uint8_t* h = host_alloc(bytes)) return h;
    if (uint8_t* m = register_anon(bytes)) { if (via_register_out) *via_register_out = true; return m; }
    return nullptr;
}

void kv_host_free(uint8_t* h, uint64_t bytes, bool via_register) {
    if (h == nullptr) return;
#if defined(__linux__) && (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906))
    hip_linux_ttm_note_unpin(bytes);
#endif
    if (via_register) {
#ifndef _WIN32
        if (strata::core::amd_combined_pin_cap_enabled()) (void) strata::core::pin_unregister(h);
        else (void) cudaHostUnregister(h);
        (void) cudaGetLastError();
        munmap(h, (size_t) bytes);
#else
        (void) bytes;
#endif
    } else {
        if (strata::core::amd_combined_pin_cap_enabled()) strata::core::host_free_guarded(h);
        else (void) cudaFreeHost(h);
        (void) cudaGetLastError();
    }
}

// ---- the elastic K/V (--kv-grow): one VMM range per state, each pool array at a chunk boundary in it
bool g_kv_elastic = false;
int64_t g_kv_elastic_init = 16384;
#include "layer_qsa_kv_grow.inl"
std::vector<std::unique_ptr<ElasticPool>> g_pools;
std::atomic<uint64_t> g_kv_elastic_grow_epoch{0};

#if defined(STRATA_USE_HIP) && defined(__linux__)
bool swift_kv_init_enabled(const char* opt, const ModelGeometry& g) {
    if (!opt || opt[0] != '1' || opt[1] != '\0' ||
        !strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) return false;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        (void) hipGetLastError();
        return false;
    }
    static PerDeviceFlag<> capable;
    return capable.get(dev, [](int d) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, d) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        return prop.warpSize == 32 && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101");
    });
}
#endif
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
    for (const auto& p : g_pools) {
        const int64_t ms = pool_slots_mapped(*p);
        const int64_t mc = (p->page_size > 0 && ms > std::numeric_limits<int64_t>::max() / p->page_size)
            ? std::numeric_limits<int64_t>::max()
            : ms * p->page_size;
        cells = std::min<int64_t>(cells, mc);
    }
    return cells;
}
int64_t qsa_kv_elastic_need(int64_t cells) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    int64_t n = 0;
    for (const auto& p : g_pools) n += pool_need(*p, cells, G);
    return n;
}
bool qsa_kv_elastic_grow(int64_t cells, const std::function<strata::core::VmmChunk()>& take) {
    if (g_pools.empty()) return true;
    if (strata::core::vmm_granularity() == 0) return false;
    if (qsa_kv_elastic_need(cells) == 0) return true;
    KvInitStream st_stream;
    for (auto& p : g_pools)
        if (!pool_grow(*p, cells, take, st_stream.s)) return false;
    if (st_stream.sync()) {
        // VMM virtual base pointers stay fixed across physical chunk maps, keeping
        // TokenGraph pointer signatures valid while tracking completed grow epochs.
        g_kv_elastic_grow_epoch.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    for (auto& p : g_pools) p->frontier.clear();
    return false;
}
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(strata::core::VmmChunk)>& give) {
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) return 0;
    int64_t n = 0;
    for (auto& p : g_pools) n += pool_shrink(*p, cells, G, give);
    if (n > 0) g_kv_elastic_grow_epoch.fetch_add(1, std::memory_order_relaxed);
    return n;
}
uint64_t qsa_kv_elastic_mapped_bytes() {
    uint64_t n = 0;
    const uint64_t G = strata::core::vmm_granularity();
    for (const auto& p : g_pools) n += (uint64_t) pool_mapped_chunks(*p, G) * G;
    return n;
}
uint64_t qsa_kv_elastic_full_bytes() {
    uint64_t n = 0;
    const uint64_t G = strata::core::vmm_granularity();
    for (const auto& p : g_pools) n += (uint64_t) p->range.chunks() * G;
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
    const bool kv_ring_off = std::getenv("STRATA_KV_RING_OFF") != nullptr;
    const bool kv_main_off = std::getenv("STRATA_KV_MAIN_OFF") != nullptr;
    if (ring_cells > 0 ? kv_ring_off : kv_main_off)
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
    const int64_t cached = []() -> int64_t {
        const char* e = std::getenv("STRATA_KV_RESIDENT_MIN");
        if (e == nullptr || e[0] == '\0') return 4096;
        char* end = nullptr;
        const long long n = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0' || n == (std::numeric_limits<long long>::max)()) return 4096;
        return n >= 1024 ? (int64_t) n : (int64_t) 4096;
    }();
    return cached;
}
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }

static uint64_t qsa_state_bytes_impl(const ModelGeometry& g, int64_t max_cells, bool with_rope,
                                      int64_t ring_cells, bool full_qsa) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    uint64_t n = 0;
    if (!(g_kv_elastic && p.mode == 0))   // the elastic K/V's pools are in their own VMM range
        n += kv_pool_bytes(s, p.slots, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    n += (uint64_t) p.pages * 4;                                               // page_table
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    if (full_qsa) {
        n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;                     // tail
        n += (uint64_t) s.idx_dim * 4;                                         // dead
        n += (uint64_t) p.pooled_rows * s.idx_dim * 4;                         // pooled
        n += 16;                                                               // block_pos
        n += strata::kernels::QsaTokenLayout(s.n_head).words * sizeof(int32_t) + 16; // token input + status
    }
    if (with_rope) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;          // cos + sin tables
    return align_up16(n) + 256;
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    return qsa_state_bytes_impl(g, max_cells, with_rope, ring_cells, /*full_qsa=*/true);
}

uint64_t mtp_kv_state_bytes(const ModelGeometry& g, int64_t max_cells, int64_t ring_cells) {
    return qsa_state_bytes_impl(g, max_cells, /*with_rope=*/false, ring_cells, /*full_qsa=*/false);
}

static uint64_t qsa_state_init_impl(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                                    const QsaState* share_rope, int64_t ring_cells, bool with_rope, bool full_qsa) {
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
        if (strata::kernels::KvDiskRegistry::instance().active_count() > 0)
            strata::kernels::KvDiskRegistry::instance().detach_layer(&st);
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
            (void) init_stream.sync();  // Wave s11p39: sync on both HIP and CUDA before destroying pool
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
        if (G == 0) {
            std::fprintf(stderr, "strata: the elastic K/V granularity is zero\n");
            return 0;
        }
        pool->off.reserve(pool->per_slot.size());
        uint64_t at = 0;
        for (const uint64_t b : pool->per_slot) {
            pool->off.push_back(at);
            if (p.slots < 0 || (b > 0 && (uint64_t) p.slots > std::numeric_limits<uint64_t>::max() / b)) return 0;
            const uint64_t raw_bytes = (uint64_t) p.slots * b;
            const uint64_t chunks = raw_bytes / G + ((raw_bytes % G != 0) ? 1ull : 0ull);
            if (chunks > std::numeric_limits<uint64_t>::max() / G) return 0;
            const uint64_t aligned = chunks * G;
            if (at > std::numeric_limits<uint64_t>::max() - aligned) return 0;
            at += aligned;
        }
        pool->n_slots = p.slots;
        pool->page_size = s.page_size;
        if (!pool->range.reserve(at)) {
            std::fprintf(stderr, "strata: the elastic K/V could not reserve or map its pools\n");
            return 0;
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (full_qsa && (kv_grow_tight_enabled() || swift_kv_init_enabled(std::getenv("STRATA_SWIFT_KV_FRONTIER"), g)))
            pool_start_frontier(*pool);
#else
        if (full_qsa && kv_grow_tight_enabled()) pool_start_frontier(*pool);
#endif
        if (!pool_grow(*pool, g_kv_elastic_init, [] { return (strata::core::VmmChunk) 0; }, init_stream.s)) {
            (void) init_stream.sync();
            std::fprintf(stderr, "strata: the elastic K/V could not reserve or map its pools\n");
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
#if defined(STRATA_USE_HIP) && defined(__linux__)
        st.map.swift_clock = full_qsa &&
            swift_kv_init_enabled(std::getenv("STRATA_SWIFT_KV_CLOCK"), g);
#endif
        if (st.kv_int8)
            st.map.hot = strata::kernels::kv_hot_config(std::getenv("STRATA_KV_HOT_RECENT"),
                                                        std::getenv("STRATA_KV_HOT_SINK"));
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) strata::kernels::kKvCtlInts);
    }
    if (full_qsa) {
        st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
        st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
        st.idx_pooled_rows = p.pooled_rows;
        const uint64_t idx_pooled_begin = c.used;
        st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
        st.idx_pooled_allocation = st.idx_pooled;
        st.idx_pooled_allocation_bytes = (size_t) (c.used - idx_pooled_begin);
        st.idx_block_pos = c.take<int32_t>(1);
    }
    const bool build_rope = with_rope && share_rope == nullptr;
    st.owns_rope = false;
    st.cos_tab = build_rope ? c.take<float>((uint64_t) max_cells * (s.n_rot / 2))
                            : (share_rope ? share_rope->cos_tab : nullptr);
    st.sin_tab = build_rope ? c.take<float>((uint64_t) max_cells * (s.n_rot / 2))
                            : (share_rope ? share_rope->sin_tab : nullptr);
    if (full_qsa) {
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
    }
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    st.host = strata::kernels::KvHostPools{};
    st.host_cpu_base = nullptr;
    st.host_device_base = nullptr;
    st.host_allocation_bytes = 0;
    if (p.mode != 0) {
        const auto disk_entry = (strata::kernels::KvDiskRegistry::instance().active_count() > 0)
                                    ? strata::kernels::KvDiskRegistry::instance().find_layer(&st)
                                    : strata::kernels::KvDiskRegistry::LayerBinding{};
        const bool disk_mode =
            (p.mode == 1 && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid && disk_entry.valid());
        const int64_t code_blocks =
            disk_mode ? (disk_entry.ring_blocks > 0 ? disk_entry.ring_blocks : strata::kernels::kKvDiskDefaultRingBlocks) : pages;
        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;
        const uint64_t code_rows = (uint64_t) code_blocks * s.n_head_kv * s.page_size;
        // Allocate the final packed image directly; host aliases embedded in graphs never move.
        if (!disk_mode && p.mode == 1 && st.kv_int8 && g_kv_cold_prompt > 0 && g_kv_cold_prompt <= max_cells &&
            s.n_head_kv == 2 && s.head_dim == 256 && s.page_size == 4 && !strata::kernels::kv_fp8_enabled())
            st.host.cold = strata::kernels::kv_cold_span(g_kv_cold_prompt, st.map.hot);
        const uint64_t saved = st.host.cold.saved_per_pool();
        const uint64_t scale_elems_per_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP);
        const uint64_t bytes =
            disk_mode
                ? (2u * code_rows * (uint64_t) s.head_dim +
                   2u * hrows * scale_elems_per_row * sizeof(uint16_t) + 4u * 256u)
                : ((uint64_t) pages * strata::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4u * 256u - 2u * saved);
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
            st.host.k_scale = hc.take<uint16_t>(hrows * scale_elems_per_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_q4) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_int8) {
            st.host.k_q = hc.take<int8_t>(code_rows * s.head_dim - saved);
            st.host.v_q = hc.take<int8_t>(code_rows * s.head_dim - saved);
            st.host.k_scale = hc.take<uint16_t>(hrows * scale_elems_per_row);
            st.host.v_scale = hc.take<uint16_t>(hrows * scale_elems_per_row);
            if (disk_mode) {
                Cursor hh{h};
                int8_t* h_kq = hh.take<int8_t>(code_rows * s.head_dim);
                int8_t* h_vq = hh.take<int8_t>(code_rows * s.head_dim);
                uint16_t* h_ks = hh.take<uint16_t>(hrows * scale_elems_per_row);
                uint16_t* h_vs = hh.take<uint16_t>(hrows * scale_elems_per_row);
                std::string kerr;
                if (!disk_entry.backing->register_layer(disk_entry.layer_id, h_kq, h_vq, h_ks, h_vs, kerr)) {
                    std::fprintf(stderr, "strata: kv_disk: register_layer(%d): %s\n",
                                 disk_entry.layer_id, kerr.c_str());
                    rollback_init();
                    return 0;
                }
            } else if (disk_entry.valid()) {
                strata::kernels::KvDiskRegistry::instance().detach_layer(&st);
            }
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
        }
    }
    // If needed, the RoPE table is built in float64 on the host and copied once on init_stream.
    // Stage cos/sin and identity page_table in a single temporary pinned buffer (falling back to pageable vectors
    // if the pin budget declines) so init_stream transfers run as true async SDMA copies.
    const size_t rope_elems = build_rope ? (size_t) max_cells * (size_t) (s.n_rot / 2) : 0u;
    const size_t rope_bytes = rope_elems * sizeof(float);
    bool device_identity = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    device_identity = full_qsa && p.mode == 0 && init_stream.s && pages > 0 && pages <= INT32_MAX &&
        swift_kv_init_enabled(std::getenv("STRATA_SWIFT_KV_DEVICE_INIT"), g);
#endif
    const size_t tab_bytes = p.mode == 0 && !device_identity ? (size_t) pages * sizeof(int32_t) : 0u;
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
    auto fail_stage = [&]() -> uint64_t {
        (void) init_stream.sync();
        release_stage();
        rollback_init();
        return 0;
    };
    std::vector<float> hc, hs;
    std::vector<int32_t> tab;
    const auto rscale = build_rope ? strata::kernels::rope_scaling() : strata::kernels::RopeScaling{};
    if (build_rope && rope_bytes > 0u) {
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
        strata::kernels::build_rope_table((int) s.n_rot, rscale, (int) max_cells, hc_ptr, hs_ptr);
        if (cudaMemcpyAsync(st.cos_tab, hc_ptr, rope_bytes, cudaMemcpyHostToDevice, init_stream.s) != cudaSuccess ||
            cudaMemcpyAsync(st.sin_tab, hs_ptr, rope_bytes, cudaMemcpyHostToDevice, init_stream.s) != cudaSuccess)
            return fail_stage();
    }
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants; a streamed state starts with nothing resident, a ring at `block % n_slots`.
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (device_identity) {
        if (!strata::kernels::kv_identity_table(st.page_table, pages, init_stream.s)) return fail_stage();
    } else
#endif
    if (p.mode == 0) {
        if (tab_bytes > 0u) {
            int32_t* tab_ptr = nullptr;
            if (pinned_stage != nullptr) {
                auto* sb = static_cast<uint8_t*>(pinned_stage);
                tab_ptr = reinterpret_cast<int32_t*>(sb + align_up16(rope_bytes) + align_up16(rope_bytes));
            } else {
                tab.resize((size_t) pages);
                tab_ptr = tab.data();
            }
            for (int64_t i = 0; i < pages; ++i) tab_ptr[(size_t) i] = (int32_t) i;
            if (cudaMemcpyAsync(st.page_table, tab_ptr, tab_bytes, cudaMemcpyHostToDevice, init_stream.s) != cudaSuccess)
                return fail_stage();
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
    if (build_rope) {
        // Do not publish device addresses from an init that fails to complete.
        st.owns_rope = true;
        if (s.n_rot == 64)
            strata::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, rscale);
    }
    if (device_identity && kv_env_flag_on("STRATA_SWIFT_KV_DEVICE_INIT_PROBE"))
        std::fprintf(stderr, "strata: Swift identity page table pages=%lld host_upload=0\n", (long long) pages);
    if (elastic_pushed && !g_pools.back()->frontier.empty() && kv_env_flag_on("STRATA_SWIFT_KV_FRONTIER_PROBE"))
        std::fprintf(stderr, "strata: Swift elastic KV frontier pool=%d planes=%zu cells=%lld\n",
                     st.kv_elastic, g_pools.back()->frontier.size(),
                     (long long) (pool_slots_mapped(*g_pools.back()) * s.page_size));
    return c.used;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells, bool with_rope) {
    return qsa_state_init_impl(g, max_cells, base, st, share_rope, ring_cells, with_rope, /*full_qsa=*/true);
}

uint64_t mtp_kv_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                           const QsaState& rope_source, int64_t ring_cells) {
    return qsa_state_init_impl(g, max_cells, base, st, &rope_source, ring_cells,
                               /*with_rope=*/false, /*full_qsa=*/false);
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    // an elastic state zeroes what is mapped (the rest is zeroed when it is mapped)
    const bool is_elastic = (st.kv_elastic >= 0 && (size_t) st.kv_elastic < g_pools.size());
    const int64_t live_slots = is_elastic
                                   ? pool_slots_mapped(*g_pools[(size_t) st.kv_elastic])
                                   : st.n_slots;
    const uint64_t slot_rows = (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2u;
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    bool coalesce = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    coalesce = st.kv_mode == 0 && st.idx_pooled_rows > 0 &&
        swift_kv_init_enabled(std::getenv("STRATA_SWIFT_QSA_ZERO_COALESCE"), g);
#endif
    auto zero_if = [cs](void* ptr, size_t n) {
        if (ptr != nullptr && n > 0u) (void) cudaMemsetAsync(ptr, 0, n, cs);
    };
    size_t cleared_kv = 0, cleared_index = 0;
    if (st.kv_hybrid) {
        zero_if(st.k_q, kv_active_copy_bytes(live_slots, st.n_slots, slot_rows * (uint64_t) s.head_dim));
        zero_if(st.k_scale, kv_active_copy_bytes(live_slots, st.n_slots, slot_rows * scale_row));
        zero_if(st.v_q4, kv_active_copy_bytes(live_slots, st.n_slots, slot_rows * q4_row));
    } else if (st.kv_q4) {
        const size_t q4_bytes = kv_active_copy_bytes(live_slots, st.n_slots, slot_rows * q4_row);
        zero_if(st.k_q4, q4_bytes);
        zero_if(st.v_q4, q4_bytes);
    } else if (st.kv_int8) {
        const size_t q8_bytes = kv_active_copy_bytes(live_slots, st.n_slots, slot_rows * (uint64_t) s.head_dim);
        const size_t sc_bytes = kv_active_copy_bytes(live_slots, st.n_slots, slot_rows * scale_row);
        zero_if(st.k_q, q8_bytes);
        zero_if(st.v_q, q8_bytes);
        zero_if(st.k_scale, sc_bytes);
        zero_if(st.v_scale, sc_bytes);
    } else {
        const size_t bytes = kv_active_copy_bytes(live_slots, st.n_slots,
                                                  slot_rows * (uint64_t) s.head_dim * sizeof(uint16_t));
        size_t span = 0;
        if (bytes > 0 && coalesce && st.kv_elastic < 0 &&
            kv_clear_range((uintptr_t) st.k_pool, bytes, (uintptr_t) st.v_pool, bytes, span)) {
            if (cudaMemsetAsync(st.k_pool, 0, span, cs) == cudaSuccess) cleared_kv = span;
            else (void) cudaGetLastError();
        }
        if (!cleared_kv) {
            zero_if(st.k_pool, bytes);
            zero_if(st.v_pool, bytes);
        }
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, stream);
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (const auto disk = strata::kernels::KvDiskRegistry::instance().find_layer(&st); disk.valid())
            disk.backing->rewind_blocks(disk.layer_id, 0);
    }
    if (st.idx_pooled_rows > 0) {
        const size_t tail = (size_t) (s.idx_block - 1) * s.idx_dim * sizeof(float);
        const size_t dead = (size_t) s.idx_dim * sizeof(float);
        int64_t active_pooled_rows = st.idx_pooled_rows;
        if (is_elastic && kv_grow_tight_enabled() && s.idx_block > 0 && s.page_size > 0) {
            const int64_t live_cells = (live_slots > INT64_MAX / s.page_size)
                                           ? INT64_MAX
                                           : std::max<int64_t>(0, live_slots) * s.page_size;
            active_pooled_rows = std::min<int64_t>(st.idx_pooled_rows, live_cells / s.idx_block + 2);
        }
        const size_t pooled = kv_active_copy_bytes(active_pooled_rows, st.idx_pooled_rows,
                                                   (uint64_t) s.idx_dim * sizeof(float));
        size_t prefix = 0, span = 0;
        if (coalesce && active_pooled_rows == st.idx_pooled_rows &&
            st.idx_pooled == st.idx_pooled_allocation && st.idx_pooled_allocation_bytes == pooled &&
            kv_clear_range((uintptr_t) st.idx_tail, tail, (uintptr_t) st.idx_dead, dead, prefix) &&
            kv_clear_range((uintptr_t) st.idx_tail, prefix, (uintptr_t) st.idx_pooled, pooled, span)) {
            if (cudaMemsetAsync(st.idx_tail, 0, span, cs) == cudaSuccess) cleared_index = span;
            else (void) cudaGetLastError();
        }
        if (!cleared_index) {
            zero_if(st.idx_tail, tail);
            zero_if(st.idx_dead, dead);
            zero_if(st.idx_pooled, pooled);
        }
    }
    if ((cleared_kv || cleared_index) && kv_env_flag_on("STRATA_SWIFT_QSA_ZERO_PROBE"))
        std::fprintf(stderr, "strata: Swift QSA zero coalesced enqueue kv=%zu index=%zu\n", cleared_kv, cleared_index);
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
#if defined(STRATA_USE_HIP)
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (const auto disk = strata::kernels::KvDiskRegistry::instance().find_layer(&st); disk.valid()) {
            strata::kernels::kv_stream_resolve_disk_dispatch(
                st.map, qsa_attn_pools(st), st.host, disk.backing->dev_for_layer(disk.layer_id),
                disk.layer_id, ids, steps, n_q, cap, qsa_shapes(g), stream);
            return;
        }
    }
#endif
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
