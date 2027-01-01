#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/verified_host_copy.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/kv_ring_verify_spans.hpp"
#include "strata/platform/host_helpers.hpp"
#include "kv_disk_backing.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_trace.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

// Wave s11p77: KV snapshot content-hash & prefix retention invariants.
static_assert(::strata::gfx1101::ext_wave5::is_kv_content_hash(1ULL));
static_assert(!::strata::gfx1101::ext_wave5::is_kv_content_hash(0ULL));
static_assert(::strata::gfx1101::ext_wave5::PrefixRetentionPolicy{}.is_valid());

namespace strata::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = strata::kernels::qsa_real_shapes().page_size;
    if (page <= 0 || upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.host.cold.active()) {
        error = "conversation snapshot: a fixed cold Q4_64 prompt is not a dense INT8 image";
        return false;
    }
    if (st.kv_hybrid && (st.kv_mode == 2 || st.kv_q4 || st.kv_int8)) {   // a streamed one reads its host copy
        error = "conversation snapshot: hybrid K8V4 cannot be a ring and needs distinct format flags";
        return false;
    }
    const auto s = strata::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim < 0 ||
        (index && g.has_indexer() && (g.idx_key_dim <= 0 || s.idx_block <= 0)) ||
        (st.kv_q4 && g.head_dim % 32) || (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_q4 ? (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                              : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && g.has_indexer() && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Snapshot tags include the hybrid V codec; never pass them to the block movers. Rotated INT8 K/V (#293,
    // STRATA_KV_ROT=1) and rotated K8V4 K (STRATA_KV_ROT=1) are distinct formats (+16): their bytes mean nothing
    // to a state that does not rotate, so a snapshot or prompt checkpoint taken with the rotation never restores
    // into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 ? 16 : 0;
    const int format = st.kv_hybrid ? hybrid_snapshot_format(st.kv_rot, hybrid_v_tq4_enabled())
                                    : qsa_kv_format(st) + rotated;
    l = {format, cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4, host ? st.host.k_scale : st.k_scale,
                nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0 &&
        strata::kernels::KvDiskRegistry::instance().find_layer(&st).valid()) {
        error = "conversation snapshot: disk-backed KV (--kv-disk) does not support conversation parking/restoration";
        return false;
    }
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                                    : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// STRATA_PARK_VRAM_MIB=N (with STRATA_PARK_ASYNC): a park also keeps the whole K/V of its image in VRAM, in a slot
// of its own, while the slots' total stays within N MiB; a restore of that image copies from the slot device to
// device (~1 ms) instead of from the host buffers over PCIe, and needs no wait for the background copy.  A slot is
// released with the image or its K/V layers (their tokens), or all at once under VRAM pressure
// (conversation_park_vram_release_all).  Host thread only; the background copy only reads a slot's bytes, and every
// reuse or free of one comes after a join (conversation_park_async_begin, release_all).
int64_t parse_env_i64(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || errno == ERANGE) return fallback;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return fallback;
    return static_cast<int64_t>(parsed);
}
struct VramKvSlot {
    void* p = nullptr;
    size_t cap = 0, used = 0;
    uint64_t tag = 0;   // 0: free (kept for reuse by size)
    int dev = -1;
    mutable uint64_t last_hit_epoch = 0;
    mutable uint64_t access_count = 0;
    uint64_t cost_depth = 0;
    double cost_stamp = 0.0;
    struct LayerParts {
        std::array<size_t, 5> offset{};
        std::array<size_t, 5> bytes{};
        uint8_t present_mask = 0;
    };
    std::unordered_map<uint64_t, LayerParts> layer_parts;   // keyed by layer dev_tag for O(1) lookup
};
struct VramKv {
    std::vector<std::unique_ptr<VramKvSlot>> slots;
    std::unordered_map<uint64_t, VramKvSlot*> slot_by_layer_tag;   // O(1) layer dev_tag -> live slot
    uint64_t next_tag = 1;       // slot and layer tags, never reused
    uint64_t access_epoch = 1;   // monotonic LRU/ARC access clock
    ::strata::gfx1101::ext_wave5::StateCostPolicy cost_policy{};
};
VramKv& vram_kv() { static VramKv v; return v; }
size_t park_vram_budget() {
    static const size_t cached = []() noexcept -> size_t {
        const int64_t mib = parse_env_i64("STRATA_PARK_VRAM_MIB", 0);
        if (mib <= 0 || static_cast<uint64_t>(mib) > (std::numeric_limits<size_t>::max)() >> 20) return 0;
        return static_cast<size_t>(mib) << 20;
    }();
    return cached;
}
bool park_trace() {
    const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_PARK_TRACE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return cached;
}
void vram_kv_unlink_layers(VramKvSlot& s) {
    auto& index = vram_kv().slot_by_layer_tag;
    for (const auto& kv : s.layer_parts) {
        const auto it = index.find(kv.first);
        if (it != index.end() && it->second == &s) index.erase(it);
    }
    s.layer_parts.clear();
}
void vram_kv_release(VramKvSlot& s) {
    vram_kv_unlink_layers(s);
    s.tag = 0;
    s.used = 0;
    s.last_hit_epoch = 0;
    s.access_count = 0;
    s.cost_depth = 0;
    s.cost_stamp = 0.0;
}   // free, kept for reuse
void vram_kv_free(VramKvSlot& s) {
    vram_kv_release(s);
    if (s.p == nullptr) { s.cap = 0; return; }
    int cur = s.dev;
    (void) cudaGetDevice(&cur);
    if (s.dev >= 0 && cur != s.dev) (void) cudaSetDevice(s.dev);
    (void) cudaFree(s.p);
    if (s.dev >= 0 && cur >= 0 && cur != s.dev) (void) cudaSetDevice(cur);
    (void) cudaGetLastError();
    s.p = nullptr; s.cap = 0;
}
// A slot of `need` bytes on `dev`: the best-fitting free one, else (the free ones freed first) a new one, rounded up
// to 64 MiB so a growing conversation's next parks reuse it, while the slots' total stays within the budget and
// 1.5 GB of VRAM stays free beside it.  nullptr, with `why`, otherwise.
VramKvSlot* vram_kv_take(size_t need, int dev, const char*& why) {
    namespace w5 = ::strata::gfx1101::ext_wave5;
    VramKv& v = vram_kv();
    if (need == 0) { why = "empty"; return nullptr; }
    const size_t budget = park_vram_budget();
    if (budget == 0) { why = "off"; return nullptr; }
    VramKvSlot* best = nullptr;
    for (auto& s : v.slots)
        if (!w5::is_kv_content_hash(s->tag) && s->dev == dev && s->cap >= need &&
            (best == nullptr || s->cap < best->cap)) best = s.get();
    if (best == nullptr) {
        size_t held = 0;
        for (size_t i = 0; i < v.slots.size();) {
            if (w5::is_kv_content_hash(v.slots[i]->tag)) {
                if (!conversation_detail::add(held, v.slots[i]->cap)) { why = "overflow"; return nullptr; }
                ++i;
                continue;
            }
            vram_kv_free(*v.slots[i]);
            v.slots.erase(v.slots.begin() + (std::ptrdiff_t) i);
        }
        constexpr size_t kAlign64M = (size_t) 64 << 20;
        constexpr size_t kReserve = (size_t) 3 << 29;
        constexpr size_t kPageUnit = (size_t) 1 << 20;
        auto to_pages = [&](size_t bytes) -> uint32_t {
            const size_t p = (bytes + (kPageUnit - 1)) / kPageUnit;
            return static_cast<uint32_t>((std::min)(p, static_cast<size_t>((std::numeric_limits<uint32_t>::max)())));
        };
        if (need > (std::numeric_limits<size_t>::max)() - (kAlign64M - 1)) { why = "overflow"; return nullptr; }
        const size_t want = (need + (kAlign64M - 1)) & ~(kAlign64M - 1);
        const uint32_t need_pages = to_pages(want);

        size_t fr = 0, tot = 0;
        const bool mem_ok = (cudaMemGetInfo(&fr, &tot) == cudaSuccess);
        if (!mem_ok) { (void) cudaGetLastError(); }
        size_t avail_budget = (held <= budget) ? (budget - held) : 0;
        size_t avail_vram = (mem_ok && fr >= kReserve) ? (fr - kReserve) : 0;

        auto admit = w5::ReclaimBeforeSlotAllocResult::try_admit(
            need_pages, to_pages(avail_budget), need_pages, to_pages(avail_vram));

        if (!admit.can_alloc_slot && !v.slots.empty()) {
            struct Victim {
                size_t idx;
                double priority;
                uint64_t last_hit;
            };
            std::vector<Victim> t1, t2;
            t1.reserve(v.slots.size());
            t2.reserve(v.slots.size());
            for (size_t i = 0; i < v.slots.size(); ++i) {
                VramKvSlot& s = *v.slots[i];
                if (!w5::is_kv_content_hash(s.tag) || s.dev != dev) continue;
                double prio = s.cost_stamp;
                (void) v.cost_policy.evaluate_pop(prio, s.cost_stamp, 0u, s.cost_depth, prio);
                Victim vic{i, prio, s.last_hit_epoch};
                if (s.access_count >= 2u) t2.push_back(vic);
                else t1.push_back(vic);
            }
            auto cmp = [](const Victim& a, const Victim& b) {
                return a.priority < b.priority || (a.priority == b.priority && a.last_hit < b.last_hit);
            };
            std::sort(t1.begin(), t1.end(), cmp);
            std::sort(t2.begin(), t2.end(), cmp);

            w5::MonotonicArcBatchState arc{};
            arc.virtual_t1_size = t1.size();
            arc.target_t1_size = (t1.size() + t2.size()) / 2u;
            std::vector<size_t> victims;
            while (!admit.can_alloc_slot && (arc.t1_idx < t1.size() || arc.t2_idx < t2.size())) {
                const bool pick_t1 = arc.pick_t1(arc.t1_idx < t1.size(), arc.t2_idx < t2.size(), false);
                const size_t v_idx = pick_t1 ? t1[arc.t1_idx++].idx : t2[arc.t2_idx++].idx;
                if (pick_t1 && arc.virtual_t1_size > 0u) --arc.virtual_t1_size;
                const size_t freed_cap = v.slots[v_idx]->cap;
                victims.push_back(v_idx);
                if (!conversation_detail::add(avail_budget, freed_cap)) avail_budget = budget;
                if (!conversation_detail::add(avail_vram, freed_cap)) avail_vram = (std::numeric_limits<size_t>::max)();
                admit = w5::ReclaimBeforeSlotAllocResult::try_admit(
                    need_pages, to_pages(avail_budget), need_pages, to_pages(avail_vram));
            }
            std::sort(victims.begin(), victims.end(), std::greater<size_t>());
            for (size_t v_idx : victims) {
                held = (v.slots[v_idx]->cap <= held) ? (held - v.slots[v_idx]->cap) : 0;
                vram_kv_free(*v.slots[v_idx]);
                v.slots.erase(v.slots.begin() + (std::ptrdiff_t) v_idx);
            }
            if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                avail_vram = (fr >= kReserve) ? (fr - kReserve) : 0;
            } else {
                (void) cudaGetLastError();
                avail_vram = 0;
            }
        }

        if (held > budget || want > budget - held) { why = "budget"; return nullptr; }
        if (!mem_ok || avail_vram < want) {
            why = "vram";
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, want) != cudaSuccess) { (void) cudaGetLastError(); why = "cudaMalloc"; return nullptr; }
        auto s = std::make_unique<VramKvSlot>();
        s->p = p; s->cap = want; s->dev = dev;
        best = s.get();
        v.slots.push_back(std::move(s));
    }
    vram_kv_unlink_layers(*best);
    best->tag = v.next_tag++;
    best->used = 0;
    best->last_hit_epoch = v.access_epoch++;
    best->access_count = 1u;
    best->cost_depth = static_cast<uint64_t>(best->cap >> 12);
    best->cost_stamp = v.cost_policy.restore_cost(0u, best->cost_depth);
    return best;
}
// The live slot on the current device holding parts under `tag` (nullptr: none, or invalid/zero tag)
const VramKvSlot* vram_kv_find(uint64_t tag) {
    namespace w5 = ::strata::gfx1101::ext_wave5;
    if (!w5::is_kv_content_hash(tag)) return nullptr;
    VramKv& v = vram_kv();
    const auto& index = v.slot_by_layer_tag;
    const auto it = index.find(tag);
    if (it == index.end() || it->second == nullptr || !w5::is_kv_content_hash(it->second->tag)) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    if (it->second->dev != dev) return nullptr;
    it->second->last_hit_epoch = v.access_epoch++;
    ++it->second->access_count;
    return it->second;
}
// Whether the slot holds, under `tag`, at least sizes[i] bytes of every part i that has any; `at` gets the offsets
bool vram_kv_locate(const VramKvSlot& s, uint64_t tag, const std::array<size_t,5>& sizes, std::array<size_t,5>& at) {
    const auto it = s.layer_parts.find(tag);
    if (it == s.layer_parts.end()) {
        for (size_t i = 0; i < sizes.size(); ++i)
            if (sizes[i] > 0) return false;
        return true;
    }
    const auto& lp = it->second;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] == 0) continue;
        if ((lp.present_mask & static_cast<uint8_t>(1u << i)) == 0 || lp.bytes[i] < sizes[i]) return false;
        at[i] = lp.offset[i];
    }
    return true;
}

struct ParkAsync {
    std::mutex mu;
    std::shared_future<int> pending;
    struct Item { uint8_t* dst; size_t n, at; };
    std::vector<Item> items;
    uint8_t* stage = nullptr;
    size_t cap = 0, used = 0;
    void* host[2] = {nullptr, nullptr};   // pinned, 4 MiB each
    cudaStream_t stream = nullptr;
    cudaEvent_t done[2] = {nullptr, nullptr};
    int dev = -1;
    bool active = false;
    VramKvSlot* slot = nullptr;   // STRATA_PARK_VRAM_MIB: the begun park's slot (the stage is not used then)
    uint64_t slot_tag = 0;        // its tag, kept past launch for the image's and its layers' tokens
};
ParkAsync& park_async() { static ParkAsync a; return a; }
constexpr size_t kParkPiece = (size_t) 4 << 20;
bool park_async_on() {
    const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_PARK_ASYNC");
        return v != nullptr && v[0] == '1';
    }();
    return cached;
}
bool on_device(const void* p) {
#if defined(STRATA_USE_HIP)
    hipPointerAttribute_t at{};
    if (hipPointerGetAttributes(&at, p) != hipSuccess) { (void) hipGetLastError(); return false; }
    return at.type == hipMemoryTypeDevice;
#elif defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) p;   // (no pointer-attribute query in the shims: the slot takes no part, as when the query fails)
    return false;
#else
    cudaPointerAttributes at{};
    if (cudaPointerGetAttributes(&at, p) != cudaSuccess) { cudaGetLastError(); return false; }
    return at.type == cudaMemoryTypeDevice;
#endif
}
// STRATA_PARK_TRACE: where conversation_kv_save's time goes since the park's begin (ms): the pointer-attribute
// queries, the host buffer resizes and the copies (into the stage, or the synchronous ones).  Read by the park trace.
struct KvSaveTrace { double attrs = 0, resize = 0, copy = 0; long resize_faults = 0; };
KvSaveTrace& kv_save_trace() { static KvSaveTrace t; return t; }
bool park_trace_on() { return park_trace(); }

bool transfer(void* dst, const void* src, size_t n, std::string& error, bool queued = false) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    if (dst == src) return true;
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = conversation_detail::copy_nonblocking(dst, src, n, queued);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

bool transfer_queued(void* dst, const void* src, size_t n, std::string& error) {
    return transfer(dst, src, n, error, true);
}

bool sync_queued(std::string& error) {
    (void)error;
    conversation_detail::drain_existing_copy_stream("conversation KV DMA completion");
    core::progress_beat();
    return true;
}

void drain_queued_on_error() {
    conversation_detail::drain_existing_copy_stream("conversation KV DMA error cleanup");
    (void)cudaGetLastError();
}

// STRATA_PARK_HOST_MEMCPY: for kv_mode != 0 (streamed/draft-ring K/V whose parts 0..3 live in pinned host memory
// st.host.*), use resize_for_overwrite() and multi-threaded host std::memcpy instead of zero-filling resize() plus
// per-segment synchronous GPU copy calls. Default ON on HIP (STRATA_USE_HIP; set STRATA_PARK_HOST_MEMCPY=0 to opt
// out); opt-in (=1) on other backends.
bool park_host_memcpy_on() {
#if defined(STRATA_USE_HIP)
    return ::strata::platform::env_bool("STRATA_PARK_HOST_MEMCPY", true);
#else
    return ::strata::platform::env_bool("STRATA_PARK_HOST_MEMCPY", false);
#endif
}

uint8_t* host_cpu_ptr(const QsaState& st, void* alias, size_t need) {
    return verified_host_alias(st.host_cpu_base, st.host_device_base, st.host_allocation_bytes, alias, need);
}

bool host_parts(const QsaState& st, const std::array<void*, 5>& aliases,
                const std::array<size_t, 5>& sizes, std::array<uint8_t*, 4>& ptrs) {
    if (st.kv_mode == 0) return false;
    for (size_t i = 0; i < ptrs.size(); ++i) {
        ptrs[i] = sizes[i] ? host_cpu_ptr(st, aliases[i], sizes[i]) : nullptr;
        if (sizes[i] && !ptrs[i]) return false;
    }
    return true;
}

int park_copy_threads() {
    const int64_t parsed = parse_env_i64("STRATA_PARK_COPY_THREADS", 8);
    if (parsed <= 0) return 8;
    return static_cast<int>(std::min<int64_t>(16, parsed));
}

struct HostCopySpan {
    uint8_t* dst;
    const uint8_t* src;
    size_t n;
};

// Persistent worker pool for parallel host-to-host K/V copies (leaked intentionally on process exit so Windows CRT
// teardown never deadlocks on parked threads; 0% CPU while idle).
class HostCopyPool {
public:
    explicit HostCopyPool(int total_threads) {
        const int target = std::max(0, total_threads - 1);
        workers_.reserve((size_t) target);
        for (int i = 0; i < target; ++i) {
            try {
                workers_.emplace_back([this] {
                    conversation_detail::background_thread_placement();
                    uint64_t seen = 0;
                    for (;;) {
                        const std::vector<HostCopySpan>* tasks = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(mu_);
                            cv_start_.wait(lk, [&] { return gen_ != seen; });
                            seen = gen_;
                            tasks = cur_tasks_;
                        }
                        if (tasks != nullptr) drain(*tasks);
                        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> lk(mu_);
                            cv_done_.notify_one();
                        }
                    }
                });
            } catch (const std::exception&) {
                break;
            }
        }
        n_workers_ = static_cast<int>(workers_.size());
    }

    void run(const std::vector<HostCopySpan>& tasks) {
        if (tasks.empty()) return;
        if (n_workers_ <= 0 || tasks.size() <= 1) {
            for (const auto& t : tasks) {
                std::memcpy(t.dst, t.src, t.n);
                core::progress_beat();
            }
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_tasks_ = &tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_.store(n_workers_, std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();
        drain(tasks);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        cur_tasks_ = nullptr;
    }

private:
    void drain(const std::vector<HostCopySpan>& tasks) {
        const size_t total = tasks.size();
        for (;;) {
            const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) return;
            const HostCopySpan& t = tasks[idx];
            std::memcpy(t.dst, t.src, t.n);
            core::progress_beat();
        }
    }

    int n_workers_ = 0;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    const std::vector<HostCopySpan>* cur_tasks_ = nullptr;
    std::atomic<size_t> next_idx_{0};
    std::atomic<int> remaining_{0};
    std::vector<std::thread> workers_;
};

void parallel_host_memcpy(const std::vector<HostCopySpan>& spans) {
    if (spans.empty()) return;
    constexpr size_t kChunk = (size_t) 4 << 20;   // 4 MiB sub-spans for even thread load balancing
    size_t needed = 0;
    for (const auto& s : spans) {
        if (s.n == 0 || s.dst == s.src) continue;
        const size_t parts = (s.n - 1) / kChunk + 1;
        if (!conversation_detail::add(needed, parts)) { needed = (std::numeric_limits<size_t>::max)(); break; }
    }
    if (needed == 0) return;
    if (needed == 1) {
        // One chunk cannot use more than one core. Do not start the pool
        // for a short conversation or wake workers merely to find no work.
        for (const auto& s : spans) if (s.n && s.dst != s.src) {
            std::memcpy(s.dst, s.src, s.n);
            core::progress_beat();
        }
        return;
    }
    static HostCopyPool* pool = new HostCopyPool(park_copy_threads());
    thread_local std::vector<HostCopySpan> chunks;
    chunks.clear();
    if (chunks.capacity() < needed) chunks.reserve(needed);
    for (const auto& s : spans) {
        if (s.n == 0 || s.dst == s.src) continue;
        size_t off = 0;
        while (off < s.n) {
            const size_t piece = std::min(kChunk, s.n - off);
            chunks.push_back({s.dst + off, s.src + off, piece});
            off += piece;
        }
    }
    pool->run(chunks);
}
} // namespace

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    return true;
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return conversation_kv_capture_bytes({}, st, g, upto, index, bytes, error) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    namespace w5 = ::strata::gfx1101::ext_wave5;
    const bool hybrid_kv = st.kv_hybrid;
    const uint32_t block_sz = static_cast<uint32_t>(std::clamp<int64_t>(l.page_size, 0, UINT32_MAX));
    const int64_t aligned_cells = (unchanged_tokens / l.page_size) * l.page_size;
    const uint32_t policy_interval =
        (hybrid_kv && block_sz > 0u) ? static_cast<uint32_t>(std::clamp<int64_t>(aligned_cells, 0, UINT32_MAX)) : 0u;
    const w5::PrefixRetentionPolicy retention_policy{
        policy_interval,
        block_sz,
        hybrid_kv,
        /*eagle_or_mtp_enabled=*/(st.kv_mode == 2)};
    if (!retention_policy.is_valid()) {
        error = "conversation snapshot: invalid prefix retention policy";
        return false;
    }
    const int64_t proof_backoff = static_cast<int64_t>(retention_policy.extra_swa_proof_blocks()) * l.page_size;
    const int64_t whole_cells = std::max<int64_t>(0, aligned_cells - proof_backoff);
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const int64_t idx_block = strata::kernels::qsa_real_shapes().idx_block;
    std::array<size_t,5> keeps{};
    for (size_t i = 0; i < dst.size(); ++i) {
        // Pre-validate reusable prefixes and source buffers before mutating `image` metadata or buffers.
        size_t keep = 0;
        if (i == 4) {
            if (index && g.has_indexer() && idx_block > 0) {
                if (!conversation_detail::product(keep, {(uint64_t) (unchanged_tokens / idx_block), (uint64_t) g.idx_key_dim, sizeof(float)})) {
                    error = "conversation snapshot: reusable prefix overflow";
                    return false;
                }
            }
        } else if (l.cells > 0) {
            keep = (sizes[i] / size_t(l.cells)) * size_t(whole_cells);
        }
        if (keep > dst[i]->size() || keep > sizes[i]) {
            error = "conversation snapshot: missing reusable prefix";
            return false;
        }
        if (sizes[i] > keep && src[i] == nullptr) {
            error = "conversation snapshot: missing state buffer";
            return false;
        }
        keeps[i] = keep;
    }
    // Already queued work must finish before the owning buffers can be
    // resized. A complete overwrite need not trust the old payload.
    if (!image.host_payload_ready() && std::any_of(keeps.begin(), keeps.end(), [](size_t n) { return n != 0; })) {
        error = "conversation snapshot: retained K/V host transfer failed";
        return false;
    }
    image.host_transfer = {};
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    // STRATA_PARK_VRAM_MIB: this layer's parts go into the park's slot under a fresh tag (0: no slot this park)
    ParkAsync& a = park_async();
    image.dev_tag = a.slot != nullptr ? vram_kv().next_tag++ : 0;
    std::array<uint8_t*, 4> hsrcs{};
    const bool fast_host = park_host_memcpy_on() && host_parts(st, src, sizes, hsrcs);
    const bool trace = park_trace_on();
    auto tick = [trace] { return trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}; };
    auto elapsed_ms = [](std::chrono::steady_clock::time_point x, std::chrono::steady_clock::time_point y) {
        return std::chrono::duration<double, std::milli>(y - x).count();
    };
    thread_local std::vector<HostCopySpan> host_spans;
    host_spans.clear();
    if (fast_host && host_spans.capacity() < 16) host_spans.reserve(16);
    bool any_queued_d2h = false;
    // Explicit failures already drain. Host span growth, buffer resize or
    // parallel memcpy may also throw after an earlier DMA borrowed the
    // image. Do not unwind the owner while those writes are pending.
    struct DrainOnThrow {
        bool& submitted;
        int depth=std::uncaught_exceptions();
        ~DrainOnThrow() {
            if (submitted && std::uncaught_exceptions()>depth) drain_queued_on_error();
        }
    } on_throw{any_queued_d2h};
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = keeps[i];
        const size_t delta = sizes[i] - keep;
        if (fast_host && i < 4) {
            if (dst[i]->size() != sizes[i]) {
                const auto t1 = tick();
                const long rf0 = trace ? conversation_trace::thread_minflt() : 0;
                dst[i]->resize_for_overwrite(sizes[i]);
                if (trace) {
                    kv_save_trace().resize += elapsed_ms(t1, tick());
                    kv_save_trace().resize_faults += conversation_trace::thread_minflt() - rf0;
                }
            }
            if (delta > 0) {
                const uint8_t* hsrc = hsrcs[i];
                if (!dst[i]->visit(keep, delta, [&](uint8_t* p, size_t n, size_t at) {
                        if (n > 0 && p != hsrc + at) host_spans.push_back({p, hsrc + at, n});
                        return true;
                    })) {
                    if (any_queued_d2h) drain_queued_on_error();
                    image.dev_tag = 0;
                    return false;
                }
            }
            if (reused_bytes) *reused_bytes = (keep > SIZE_MAX - *reused_bytes) ? SIZE_MAX : (*reused_bytes + keep);
            continue;
        }
        if (a.slot != nullptr) {
            VramKvSlot& s = *a.slot;
            const bool fits = src[i] != nullptr && sizes[i] > 0 && sizes[i] <= s.cap && s.used <= s.cap - sizes[i] &&
                              (st.kv_mode == 0 || on_device(src[i]));
            const auto rollback_slot_tag = [&]() {
                const uint64_t old_tag = image.dev_tag;
                if (::strata::gfx1101::ext_wave5::is_kv_content_hash(old_tag)) {
                    auto it = s.layer_parts.find(old_tag);
                    if (it != s.layer_parts.end()) {
                        for (int p_idx = 0; p_idx < 5; ++p_idx) {
                            if ((it->second.present_mask & static_cast<uint8_t>(1u << p_idx)) != 0u &&
                                it->second.bytes[p_idx] <= s.used) {
                                s.used -= it->second.bytes[p_idx];
                            }
                        }
                        s.layer_parts.erase(it);
                    }
                    vram_kv().slot_by_layer_tag.erase(old_tag);
                }
                image.dev_tag = 0;
            };
            if (fits) {
                const size_t at0 = s.used;
                const cudaError_t e = conversation_detail::copy_nonblocking(static_cast<uint8_t*>(s.p) + at0, src[i], sizes[i], true);
                if (e != cudaSuccess) {
                    if (any_queued_d2h) drain_queued_on_error();
                    rollback_slot_tag();
                    error = std::string("conversation snapshot slot copy: ") + cudaGetErrorString(e);
                    return false;
                }
                auto& lp = s.layer_parts[image.dev_tag];
                lp.offset[i] = at0;
                lp.bytes[i] = sizes[i];
                lp.present_mask |= static_cast<uint8_t>(1u << i);
                vram_kv().slot_by_layer_tag[image.dev_tag] = &s;
                s.used += sizes[i];
                if (dst[i]->size() != sizes[i]) dst[i]->resize_for_overwrite(sizes[i]);
                if (delta > 0 && !dst[i]->visit(keep, delta, [&](uint8_t* p, size_t n, size_t at) {
                        if (n > 0) a.items.push_back({p, n, at0 + at});
                        return true;
                    })) {
                    if (any_queued_d2h) drain_queued_on_error();
                    rollback_slot_tag();
                    return false;
                }
            } else {
                if (dst[i]->size() != sizes[i]) dst[i]->resize_for_overwrite(sizes[i]);
                if (delta > 0 && !dst[i]->visit(keep, delta, [&](uint8_t* p, size_t n, size_t at) {
                        if (!n) return true;
                        any_queued_d2h = true;
                        return transfer_queued(p, src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr, n, error);
                    })) {
                    if (any_queued_d2h) drain_queued_on_error();
                    rollback_slot_tag();
                    return false;
                }
            }
            if (reused_bytes) *reused_bytes = (keep > SIZE_MAX - *reused_bytes) ? SIZE_MAX : (*reused_bytes + keep);
            continue;
        }
        // Fast skip for zero-byte or fully unchanged prefix parts (no resize_for_overwrite/device query/visit needed).
        if (delta == 0) {
            if (dst[i]->size() != sizes[i]) dst[i]->resize_for_overwrite(sizes[i]);
            if (reused_bytes) *reused_bytes = (keep > SIZE_MAX - *reused_bytes) ? SIZE_MAX : (*reused_bytes + keep);
            continue;
        }
        // STRATA_PARK_ASYNC: device bytes go to the VRAM stage now and into the buffer on the background thread
        const auto t0 = tick();
        const bool staged = a.active && src[i] != nullptr && delta <= a.cap && a.used <= a.cap - delta &&
                            (st.kv_mode == 0 || on_device(src[i]));
        const auto t1 = tick();
        const long rf0 = trace ? conversation_trace::thread_minflt() : 0;
        if (dst[i]->size() != sizes[i]) dst[i]->resize_for_overwrite(sizes[i]);
        const auto t2 = tick();
        if (trace) kv_save_trace().resize_faults += conversation_trace::thread_minflt() - rf0;
        const bool copied = dst[i]->visit(keep, delta, [&](uint8_t* p, size_t n, size_t at) {
                if (!n) return true;
                const uint8_t* s = src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr;
                if (!staged) {
                    any_queued_d2h = true;
                    return transfer_queued(p, s, n, error);
                }
                const cudaError_t e = conversation_detail::copy_nonblocking(a.stage + a.used, s, n, true);
                if (e != cudaSuccess) { error = std::string("conversation snapshot stage copy: ") + cudaGetErrorString(e); return false; }
                a.items.push_back({p, n, a.used});
                a.used += n;
                return true;
            });
        if (trace) {
            KvSaveTrace& t = kv_save_trace();
            t.attrs += elapsed_ms(t0, t1); t.resize += elapsed_ms(t1, t2); t.copy += elapsed_ms(t2, tick());
        }
        if (!copied) {
            if (any_queued_d2h) drain_queued_on_error();
            image.dev_tag = 0;
            return false;
        }
        if (reused_bytes) *reused_bytes = (keep > SIZE_MAX - *reused_bytes) ? SIZE_MAX : (*reused_bytes + keep);
    }
    if (!host_spans.empty()) {
        const auto tc0 = tick();
        parallel_host_memcpy(host_spans);
        host_spans.clear();
        if (trace) kv_save_trace().copy += elapsed_ms(tc0, tick());
    }
    if (any_queued_d2h) {
        const auto ts0 = tick();
        const bool ok = sync_queued(error);
        if (trace) kv_save_trace().copy += elapsed_ms(ts0, tick());
        if (!ok) { image.dev_tag = 0; return false; }
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (st.kv_hybrid && (image.format == 3 || image.format == 19)) {
        error = "conversation snapshot: legacy K8V4 has no V codec tag; re-prefill the prompt";
        return false;
    }
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

namespace {
// After the authoritative pools were rewritten: the VRAM slots of a streamed state still hold the outgoing
// conversation, so resolve must refill them before any attention reads (shared by restore and direct copy).
bool refresh_residency(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error,
                       cudaStream_t stream = nullptr) {
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, stream);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = strata::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto - 1) / shapes.page_size + 1;
        strata::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, stream);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}

// A direct copy between two streamed states that are carved alike on one device (a batch slot's and the solo
// session's) can take the source's residency with it: the VRAM slots' pages and the map, device to device.  The
// reset above empties them, and the copied conversation then reads every block it attends to from the host copy
// again, a page at a time: measured on 2x RTX 3090 (1M context, 32K cells in VRAM, a 35K-token conversation), the
// windows behind an admission took 23 + 19 ms where the same windows take 12 + 10 once their blocks are in, and a
// solo request behind a slot's hand-back read 11% of 175K block reads from RAM (0.4% in a session that was never
// copied).  The pages are the source's view of the same bytes the host copy just received: a writer updates the
// host copy always and a slot's page when its block is resident, on either state, so a page copied here says what
// its block says in the target's host copy for every cell the conversation holds.  The call counters stay the
// target's.  Opt-in (#5864, off until the two-card measurement): STRATA_KV_COPY_RESIDENT=1; unset, the reset, as
// before.  False: not applicable (the caller resets).
bool copy_residency(const QsaState& from, const QsaState& to, const ModelGeometry& g, bool queued, bool& copied,
                    std::string& error) {
    copied = false;
    const bool on = ::strata::platform::env_bool("STRATA_KV_COPY_RESIDENT", false);
    const auto& mf = from.map;
    const auto& mt = to.map;
    if (!on || from.kv_mode != 1 || to.kv_mode != 1 || from.n_slots != to.n_slots || mf.n_slots != mt.n_slots ||
        mf.n_blocks != mt.n_blocks || mf.n_slots <= 0 || mf.n_blocks < 0 || !mf.page_table || !mt.page_table || !mf.slot_block ||
        !mt.slot_block || !mf.slot_stamp || !mt.slot_stamp || !mf.slot_ref || !mt.slot_ref || !mf.ctl || !mt.ctl)
        return true;
    const auto s = strata::kernels::qsa_real_shapes();
    if (s.page_size <= 0 || from.n_slots > (std::numeric_limits<int64_t>::max)() / s.page_size) return true;
    Layout lr{};
    if (!layout(from, g, from.n_slots * s.page_size, false, lr, error)) return false;   // the slots' pages: n_slots pages a pool
    const auto src = pools(from, true);
    const auto dst = pools(to, true);
    const std::array<size_t,4> sizes = {lr.data, lr.value_data, lr.scales, lr.value_scales};
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && (!src[i] || !dst[i])) return true;   // (a pool this format does not have in VRAM: the reset)
    bool any_enqueued = false;
    auto put = [&](void* d, const void* f, size_t bytes) {
        if (!bytes || d == f) return true;
        const cudaError_t e = conversation_detail::copy_nonblocking(d, f, bytes, true);
        if (e == cudaSuccess) {
            any_enqueued = true;
            return true;
        }
        if (any_enqueued) drain_queued_on_error();
        error = std::string("conversation snapshot residency copy: ") + cudaGetErrorString(e);
        return false;
    };
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && !put(dst[i], src[i], sizes[i])) return false;
    size_t per_slot = 0, page_table_bytes = 0;
    if (!conversation_detail::product(per_slot, {static_cast<uint64_t>(mf.n_slots), sizeof(int32_t)}) ||
        !conversation_detail::product(page_table_bytes, {static_cast<uint64_t>(mf.n_blocks), sizeof(int32_t)})) {
        if (any_enqueued) drain_queued_on_error();
        error = "conversation snapshot residency copy: table byte count overflow";
        return false;
    }
    if (!put(mt.page_table, mf.page_table, page_table_bytes) ||
        !put(mt.slot_block, mf.slot_block, per_slot) || !put(mt.slot_stamp, mf.slot_stamp, per_slot) ||
        !put(mt.slot_ref, mf.slot_ref, per_slot) ||
        !put(mt.ctl, mf.ctl, 4 * sizeof(int32_t)))   // the epoch, the clock hand, the last call's misses and overflow
        return false;
    if (!queued && any_enqueued && !sync_queued(error)) return false;
    copied = true;
    return true;
}
} // namespace

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error, bool queued) {
    Layout lf{}, lt{};
    if (!layout(from, g, upto, index, lf, error) || !valid(from, lf, upto, error) ||
        !layout(to, g, upto, index, lt, error) || !valid(to, lt, upto, error)) return false;
    if (lf.format != lt.format || lf.cells != lt.cells || lf.page_size != lt.page_size ||
        lf.pooled_rows != lt.pooled_rows || lf.data != lt.data || lf.value_data != lt.value_data ||
        lf.scales != lt.scales || lf.value_scales != lt.value_scales || lf.pooled != lt.pooled) {
        error = "conversation snapshot: direct K/V copy between different layouts";
        return false;
    }
    // The same bytes conversation_kv_save + conversation_kv_restore move, without the host image: each part
    // straight from the source's authoritative pool into the target's (device or mapped host memory), through the
    // private non-blocking stream the other snapshot copies use (complete on return, before the residency refresh).
    // `queued`: a streamed state's refresh follows its copies on the SAME private stream.
    // The slot caller's existing device fence covers both, no cross-stream event handoff.
    if (&from == &to) return true;
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {lf.data, lf.value_data, lf.scales, lf.value_scales, lf.pooled};
    // Same-device slot admission has already synchronized its source
    // and target stages. On verified streamed host pools, use the existing
    // parallel CPU copy rather than a GPU runtime transfer between host
    // aliases. Opt-in pending physical throughput/visibility measurement.
    std::array<uint8_t*, 4> hsrc{}, hdst{};
    const std::array<size_t, 4> host_sizes{sizes[0], sizes[1], sizes[2], sizes[3]};
    const bool host_direct = ::strata::platform::env_bool("STRATA_SLOT_COPY_HOST_MEMCPY", false) &&
        host_parts(from, src, sizes, hsrc) && host_parts(to, dst, sizes, hdst) &&
        nonoverlapping_host_copies(hsrc, hdst, host_sizes);
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && (!src[i] || !dst[i])) {
            error = "conversation snapshot: missing state buffer";
            return false;
        }
    bool any_enqueued = false;
    // Enqueue the pooled index first so D2D can overlap the host planes.
    const size_t start = host_direct ? 4 : 0;
    for (size_t i = start; i < sizes.size(); ++i) {
        if (!sizes[i] || dst[i] == src[i]) continue;
        const cudaError_t e = conversation_detail::copy_nonblocking(dst[i], src[i], sizes[i], true);
        if (e != cudaSuccess) {
            if (any_enqueued) drain_queued_on_error();
            error = std::string("conversation snapshot direct copy: ") + cudaGetErrorString(e);
            return false;
        }
        any_enqueued = true;
    }
    if (host_direct) {
        try {
            thread_local std::vector<HostCopySpan> spans;
            spans.clear();
            for (size_t i = 0; i < host_sizes.size(); ++i)
                if (host_sizes[i] && hsrc[i] != hdst[i]) spans.push_back({hdst[i], hsrc[i], host_sizes[i]});
            parallel_host_memcpy(spans);
            spans.clear();
        } catch (const std::exception&) {
            if (any_enqueued) drain_queued_on_error();
            error = "conversation snapshot direct host copy: planning allocation failed";
            return false;
        }
    }
    if (!queued && any_enqueued && !sync_queued(error)) return false;
    bool resident = false;
    if (!copy_residency(from, to, g, queued, resident, error)) {
        if (any_enqueued) drain_queued_on_error();
        return false;
    }
    if (resident) {
        const auto status = cudaGetLastError();
        if (status == cudaSuccess) return true;
        error = std::string("conversation snapshot residency copy: ") + cudaGetErrorString(status);
        return false;
    }
    cudaStream_t refresh_stream=nullptr;
    if (queued && any_enqueued && to.kv_mode != 0) {
        const auto e=conversation_detail::private_stream(refresh_stream);
        if (e!=cudaSuccess) {
            drain_queued_on_error();
            error=std::string("conversation snapshot refresh stream: ")+cudaGetErrorString(e);
            return false;
        }
    }
    // Both reset and ring refill already accept a stream. Placing them on
    // the source-copy stream removes the event record + legacy wait for
    // every layer, and avoids re-recording a still-pending HIP event.
    return refresh_residency(to,g,upto,error,refresh_stream);
}

bool conversation_kv_available(const ConversationKv& image, std::string& error) {
    if (!image.host_transfer.valid()) return true;
    if (const auto* slot = vram_kv_find(image.dev_tag)) {
        const std::array<size_t, 5> sizes = {
            image.k.size(), image.v.size(), image.k_scale.size(), image.v_scale.size(), image.pooled.size()};
        std::array<size_t, 5> offsets{};
        if (vram_kv_locate(*slot, image.dev_tag, sizes, offsets)) return true;
    }
    if (image.host_payload_ready()) return true;
    error = "conversation snapshot: background K/V transfer failed";
    return false;
}

namespace {
bool restore_kv_parts(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto,
                      const std::array<size_t, 5>& sizes, const VramKvSlot* slot, std::string& error, bool defer) {
    const std::array<const ConversationBuffer*, 5> src = {
        &image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    auto finish = [&](bool queued) {
        if (!defer) {
            if (queued && !sync_queued(error)) return false;
            return refresh_residency(st, g, upto, error);
        }
        // The stage owns the completion fence and error guard. Always order
        // residency on its private stream, including empty authoritative pools.
        cudaStream_t stream = nullptr;
        if (st.kv_mode != 0) {
            const auto status = conversation_detail::private_stream(stream);
            if (status != cudaSuccess) {
                error = std::string("conversation restore stream: ") + cudaGetErrorString(status);
                return false;
            }
        }
        return refresh_residency(st, g, upto, error, stream);
    };
    std::array<size_t, 5> off{};
    if (slot != nullptr && !vram_kv_locate(*slot, image.dev_tag, sizes, off)) {
        slot = nullptr;
        conversation_park_join();
    }
    if (slot != nullptr) {
        bool queued = false;
        for (size_t i = 0; i < src.size(); ++i) {
            if (!sizes[i]) continue;
            if (!dst[i]) {
                if (queued && !defer) drain_queued_on_error();
                error = "conversation snapshot: missing state buffer";
                return false;
            }
            if (!transfer_queued(dst[i], static_cast<const uint8_t*>(slot->p) + off[i], sizes[i], error)) {
                if (queued && !defer) drain_queued_on_error();
                return false;
            }
            queued = true;
        }
        return finish(queued);
    }
    if (!image.host_payload_ready()) {
        error = "conversation snapshot: background K/V transfer failed";
        return false;
    }
    std::array<uint8_t*, 4> hdsts{};
    if (park_host_memcpy_on() && host_parts(st, dst, sizes, hdsts)) {
        thread_local std::vector<HostCopySpan> host_spans;
        host_spans.clear();
        if (host_spans.capacity() < 16) host_spans.reserve(16);
        for (size_t i = 0; i < 4; ++i) {
            if (!sizes[i]) continue;
            if (!dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
            uint8_t* hdst = hdsts[i];
            if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                    if (n > 0 && hdst + at != p) host_spans.push_back({hdst + at, p, n});
                    return true;
                })) return false;
        }
        // Enqueue GPU pooled-index H2D before running parallel CPU host memcpy so they overlap cleanly.
        bool queued = false;
        if (sizes[4] > 0) {
            if (!dst[4]) { error = "conversation snapshot: missing state buffer"; return false; }
            if (!src[4]->visit(0, sizes[4], [&](const uint8_t* p, size_t n, size_t at) {
                    if (!n) return true;
                    if (!transfer_queued(static_cast<uint8_t*>(dst[4]) + at, p, n, error)) return false;
                    queued = true;
                    return true;
                })) {
                if (queued && !defer) drain_queued_on_error();
                return false;
            }
        }
        try {
            if (!host_spans.empty()) parallel_host_memcpy(host_spans);
        } catch (...) {
            host_spans.clear();
            if (queued && !defer) drain_queued_on_error();
            throw;
        }
        host_spans.clear();
        return finish(queued);
    }
    bool queued = false;
    for (size_t i = 0; i < src.size(); ++i) {
        if (!sizes[i]) continue;
        if (!dst[i]) {
            if (queued && !defer) drain_queued_on_error();
            error = "conversation snapshot: missing state buffer";
            return false;
        }
        if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                if (!n) return true;
                if (!transfer_queued(static_cast<uint8_t*>(dst[i]) + at, p, n, error)) return false;
                queued = true;
                return true;
            })) {
            if (queued && !defer) drain_queued_on_error();
            return false;
        }
    }
    return finish(queued);
}
} // namespace

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error, bool defer) {
    const VramKvSlot* slot = vram_kv_find(image.dev_tag);
    if (slot == nullptr) conversation_park_join();
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    const std::array<size_t, 5> sizes = {
        image.k.size(), image.v.size(), image.k_scale.size(), image.v_scale.size(), image.pooled.size()};
    return restore_kv_parts(image, st, g, upto, sizes, slot, error, defer);
}

bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                    int64_t captured, int64_t upto, bool index, std::string& error, bool defer) {
    const VramKvSlot* slot = vram_kv_find(image.dev_tag);
    if (slot == nullptr) conversation_park_join();
    if (upto < 0 || upto > captured) {
        error = "conversation snapshot: prefix beyond the captured K/V";
        return false;
    }
    if (!conversation_kv_validate(image, st, g, captured, index, error)) return false;
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t, 5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*, 5> src = {
        &image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] > src[i]->size()) { error = "conversation snapshot: prefix beyond the K/V payload"; return false; }
    return restore_kv_parts(image, st, g, upto, sizes, slot, error, defer);
}

bool conversation_kv_restore_host_batch(const SavedConversation& image, const SessionState& ss,
                                        const ModelGeometry& g, const QsaState* draft, int64_t captured,
                                        int64_t upto, bool& handled, std::string& error) {
    handled = false;
    if (!park_host_memcpy_on() || captured < 0 || upto < 0 || upto > captured || ss.qsa_alloc < 0 || ss.qsa_ord0 < 0 ||
        ss.qsa_ord0 > g.n_qsa_layers() || ss.qsa_alloc > g.n_qsa_layers() - ss.qsa_ord0 ||
        (ss.qsa_alloc && !ss.qsa_states)) return true;
    const size_t layers = size_t(ss.qsa_alloc);
    const size_t count = layers + (draft ? 1 : 0);
    if (count < 2 || image.kv.size() != count) return true;
    struct Range { uintptr_t begin, end; };
    std::vector<HostCopySpan> host, index;
    std::vector<Range> targets, aliases, index_targets;
    auto state = [&](size_t i) -> const QsaState& {
        return i < layers ? ss.qsa_states[size_t(ss.qsa_ord0) + i] : *draft;
    };
    auto range = [](const void* p, size_t n, Range& r) {
        const auto at = reinterpret_cast<uintptr_t>(p);
        if (!at || n > UINTPTR_MAX - at) return false;
        r = {at, at + n};
        return true;
    };
    try {
        // Entire plan before the first write. Only verified host-backed
        // planes are admitted, with no device snapshot slot or pending DMA.
        // This also makes all CPU destination spans independent; neither a
        // shared allocation/view nor an overlapping alias enters the batch.
        for (size_t i = 0; i < count; ++i) {
            const auto& st = state(i);
            const auto& k = image.kv[i];
            if (st.kv_mode == 0 || k.dev_tag || !k.host_payload_ready()) return true;
            Layout l{};
            std::string why;
            if (!layout(st, g, upto, i < layers, l, why) || !valid(st, l, upto, why) ||
                !conversation_kv_validate(k, st, g, captured, i < layers, why)) return true;
            const std::array<size_t,5> sizes={l.data,l.value_data,l.scales,l.value_scales,l.pooled};
            const auto dst = pools(st);
            const std::array<const ConversationBuffer*,5> src={&k.k,&k.v,&k.k_scale,&k.v_scale,&k.pooled};
            std::array<uint8_t*,4> hdst{};
            if (!host_parts(st,dst,sizes,hdst)) return true;
            for (size_t j=0;j<sizes.size();++j) {
                if (!sizes[j]) continue;
                if (sizes[j]>src[j]->size() || !dst[j]) return true;
                Range t{};
                if (!range(dst[j],sizes[j],t)) return true;
                if (j<4) {
                    aliases.push_back(t);
                    if (!range(hdst[j],sizes[j],t)) return true;
                    targets.push_back(t);
                } else index_targets.push_back(t);
                auto* dest = j<4?hdst[j]:static_cast<uint8_t*>(dst[j]);
                auto& spans = j<4?host:index;
                if (!src[j]->visit(0,sizes[j],[&](const uint8_t* p,size_t n,size_t at) {
                        if (n && dest+at!=p) spans.push_back({dest+at,p,n});
                        return true;
                    })) return true;
            }
        }
        if (host.empty()) return true;
        auto disjoint = [](std::vector<Range>& ranges) {
            std::sort(ranges.begin(),ranges.end(),[](const Range& a,const Range& b){return a.begin<b.begin;});
            for (size_t i=1;i<ranges.size();++i) if (ranges[i-1].end>ranges[i].begin) return false;
            return true;
        };
        auto intersects = [](const std::vector<Range>& ranges, Range src) {
            const auto it=std::lower_bound(ranges.begin(),ranges.end(),src.begin,
                                            [](const Range& a,uintptr_t b){return a.end<=b;});
            return it!=ranges.end() && it->begin<src.end;
        };
        if (!disjoint(targets) || !disjoint(aliases) || !disjoint(index_targets)) return true;
        for (const auto& t:index_targets) if (intersects(targets,t) || intersects(aliases,t)) return true;
        for (const auto& span:host) {
            Range src{};
            if (!range(span.src,span.n,src) || intersects(targets,src) || intersects(index_targets,src)) return true;
        }
    } catch (const std::bad_alloc&) {
        return true; // no writes, the existing bounded per-layer path works
    } catch (const std::length_error&) {
        return true;
    }
    handled = true;
    // The pooled device-index transfers overlap the complete CPU K/V copy.
    // Exactly one host worker dispatch instead of one per layer; the map
    // reset/ring fill is queued only AFTER all authoritative CPU bytes land.
    for (const auto& span:index) if (!transfer_queued(span.dst,span.src,span.n,error)) return false;
    try {
        parallel_host_memcpy(host);
    } catch (const std::bad_alloc&) {
        // Scratch/pool setup can fail before any worker starts. The input
        // plan itself is complete; copy it serially without more allocations.
        for (const auto& span:host) {
            std::memcpy(span.dst,span.src,span.n);
            core::progress_beat();
        }
    }
    cudaStream_t stream=nullptr;
    const auto status=conversation_detail::private_stream(stream);
    if (status!=cudaSuccess) {
        error=std::string("conversation restore stream: ")+cudaGetErrorString(status);
        return false;
    }
    for(size_t i=0;i<count;++i) if(!refresh_residency(state(i),g,upto,error,stream)) return false;
    return true;
}

bool conversation_kv_part_sizes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                                std::array<uint64_t, 5>& sizes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    return true;
}

#include "conversation_snapshot_swap_async.inl"

} // namespace strata::core
