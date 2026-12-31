// src/q4lite/q4_tier.cu - GpuModel::load_experts: routed experts tiered across VRAM, zero-copy pinned DDR5 RAM, and optional Read-Only SSD (see q4_tier.hpp)
#include "q4_env.hpp"
#include "q4_model.hpp"
#include "q4_tier.hpp"

#include "strata/platform/direct_file.hpp"
#include "strata/platform/host_helpers.hpp"
#include "strata/platform/memory.hpp"

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>

namespace strata::q4lite {

namespace {
constexpr size_t kStage = 64ull << 20;
constexpr int kDefaultRoSsdRingSlots = 256;

std::atomic<uint64_t> g_redundant_load_skips{0};
std::atomic<uint64_t> g_redundant_load_bytes_saved{0};
std::atomic<uint64_t> g_redundant_stage_layer_skips{0};
std::atomic<uint64_t> g_redundant_slab_tab_updates_skipped{0};
std::atomic<uint64_t> g_direct_host_window_reads{0};

std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }

bool eq_icase(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

// Dynamic env parsing (zero static-const getenv, zero stale env caching, zero std::atoi).
int64_t parse_pos_i64_env(const char* name) {
    const int v = strata::platform::parse_env_int(name, 0);
    return v > 0 ? static_cast<int64_t>(v) : 0;
}

bool parse_bool_env_dynamic(const char* name, bool dflt) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return dflt;
    if (eq_icase(s, "0") || eq_icase(s, "false") || eq_icase(s, "off") || eq_icase(s, "no")) return false;
    if (eq_icase(s, "1") || eq_icase(s, "true") || eq_icase(s, "on") || eq_icase(s, "yes")) return true;
    return dflt;
}

uint64_t tier_hip_safe_cap_mib() {
    int64_t v = parse_pos_i64_env("STRATA_HIP_SAFE_CAP_MIB");
    if (v <= 0) v = parse_pos_i64_env("STRATA_SAFE_HIP_CAP_MIB");
    if (v <= 0) v = parse_pos_i64_env("STRATA_VRAM_CAP_MIB");
    return v > 0 ? static_cast<uint64_t>(v) : 0ull;
}

uint64_t tier_vram_headroom_mib() {
    const int64_t v = parse_pos_i64_env("STRATA_Q4_VRAM_HEADROOM_MIB");
    return v > 0 ? static_cast<uint64_t>(v) : 0ull;
}

uint64_t tier_ram_budget_mib() {
    const int64_t v = parse_pos_i64_env("STRATA_Q4_RAM_BUDGET_MIB");
    return v > 0 ? static_cast<uint64_t>(v) : 0ull;
}

bool tier_ro_ssd_enabled() {
    return parse_bool_env_dynamic("STRATA_Q4_RO_SSD_TIER", false) &&
           !parse_bool_env_dynamic("STRATA_STRICT_ZERO_SSD", false);
}

int tier_ro_ssd_ring_slots() {
    const int v = strata::platform::parse_env_int("STRATA_Q4_RO_SSD_RING_SLOTS", kDefaultRoSsdRingSlots);
    return std::clamp(v, 32, 4096);
}

// Auto pinned-RAM ceiling when STRATA_Q4_RO_SSD_TIER=1 and STRATA_Q4_RAM_BUDGET_MIB is unset:
// leave 10 GiB for OS / PLE / host runtime on >= 16 GiB systems (e.g., ~22 GiB on 32 GB DDR5).
uint64_t tier_auto_ram_budget_bytes() {
    const uint64_t phys = strata::platform::total_physical_memory();
    if (phys == 0) return 0;
    const uint64_t reserve = 10ull << 30;
    if (phys > reserve + (4ull << 30)) return phys - reserve;
    return phys / 2;
}

// Cached cudaDevAttrIntegrated per device index [0, 15] to avoid redundant driver attribute queries.
bool tier_device_integrated(int device) {
    static std::atomic<int> cache[16] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    };
    if (device >= 0 && device < 16) {
        const int cached = cache[device].load(std::memory_order_relaxed);
        if (cached >= 0) return cached != 0;
    }
    int integ = 0;
    if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int val = integ != 0 ? 1 : 0;
    if (device >= 0 && device < 16) cache[device].store(val, std::memory_order_relaxed);
    return val != 0;
}

// Strictly Read-Only SSD 3rd tier stager (0 B SSD writes):
// Opens the .strata model file read-only via DirectFile (O_DIRECT / FILE_FLAG_NO_BUFFERING) and streams
// cold expert misses on demand into a sector-aligned, zero-copy GPU-mapped pinned DDR5 ring buffer.
class ReadOnlySsdStager final : public ExpertStager {
public:
    ReadOnlySsdStager() = default;
    ~ReadOnlySsdStager() override {
        // Close OS file handle safely on static teardown; GPU pinned memory is freed explicitly in release()
        // (and reclaimed by the OS at process exit without calling CUDA/HIP APIs during atexit).
        df_.close();
    }

    void release() {
        df_.close();
        if (ring_raw_) { cudaFreeHost(ring_raw_); ring_raw_ = nullptr; }
        if (ridx_host_) { cudaFreeHost(ridx_host_); ridx_host_ = nullptr; }
        if (h_tab_pinned_) { cudaFreeHost(const_cast<uint8_t**>(h_tab_pinned_)); h_tab_pinned_ = nullptr; }
        ring_host_ = nullptr;
        ring_dev_ = nullptr;
        ridx_cap_ = 0;
        slots_ = 0;
        stride_ = 0;
        file_off_.clear();
        body_bytes_.clear();
        is_ssd_.clear();
        layer_has_ssd_.clear();
        h_tab_.clear();
        d_tab_shadow_.clear();
        slot_owner_.clear();
        slot_stamp_.clear();
        slot_of_.clear();
        seen_gen_.clear();
        seen_epoch_ = 0u;
        miss_.clear();
        changed_.clear();
    }

    bool init(const std::string& path,
              uint64_t file_base,
              int n_exp,
              int req_slots,
              uint64_t max_ssd_bytes,
              const std::vector<ExpertDesc>& experts,
              const std::vector<uint64_t>& file_off,
              const std::vector<uint8_t>& tier,
              const std::vector<const uint8_t*>& initial_slabs,
              const uint8_t** d_tab,
              std::string& err) {
        release();
        if (!df_.open(path, err)) { err = "RO SSD tier: " + err; return false; }
        align_ = std::max<uint32_t>(platform::DirectFile::alignment(), df_.sector_alignment());
        if (align_ == 0 || (align_ & (align_ - 1)) != 0) align_ = 4096u;
        const size_t n = experts.size();
        const size_t n_layers = n_exp > 0 ? (n / static_cast<size_t>(n_exp)) : 0u;
        layer_has_ssd_.assign(n_layers, 0u);
        int ssd_count = 0;
        for (size_t k = 0; k < n; ++k) {
            if (tier[k] != 2) continue;
            if (((file_base + file_off[k]) & static_cast<uint64_t>(align_ - 1)) != 0) {
                err = "RO SSD tier: expert slab offset not aligned to direct I/O sector size";
                release();
                return false;
            }
            ++ssd_count;
            if (n_exp > 0) {
                const size_t il = k / static_cast<size_t>(n_exp);
                if (il < layer_has_ssd_.size()) layer_has_ssd_[il] = 1u;
            }
        }
        if (max_ssd_bytes == 0 || max_ssd_bytes > std::numeric_limits<uint32_t>::max() - align_) {
            err = "RO SSD tier: invalid max_ssd_bytes";
            release();
            return false;
        }
        stride_ = static_cast<size_t>((max_ssd_bytes + align_ - 1) & ~static_cast<uint64_t>(align_ - 1));
        // Cap ring slots to actual SSD expert count to avoid pinned-RAM slack when only a few experts spill.
        slots_ = std::min<int>(std::max(req_slots, 1), std::max(ssd_count, 1));
        if (stride_ == 0 || static_cast<size_t>(slots_) > (std::numeric_limits<size_t>::max() - static_cast<size_t>(align_)) / stride_) {
            err = "RO SSD tier: ring buffer size overflow";
            release();
            return false;
        }
        const size_t raw_bytes = static_cast<size_t>(slots_) * stride_ + static_cast<size_t>(align_);
        void* raw = nullptr;
        cudaError_t e = cudaHostAlloc(&raw, raw_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
        if (e != cudaSuccess || raw == nullptr) {
            err = cuda_err(e, "RO SSD tier: cudaHostAlloc (ring, " + std::to_string(raw_bytes >> 20) + " MiB)");
            release();
            return false;
        }
        void* dp = nullptr;
        e = cudaHostGetDevicePointer(&dp, raw, 0);
        if (e != cudaSuccess || dp == nullptr) {
            err = (e != cudaSuccess) ? cuda_err(e, "RO SSD tier: cudaHostGetDevicePointer")
                                     : "RO SSD tier: cudaHostGetDevicePointer returned null device pointer";
            cudaFreeHost(raw);
            release();
            return false;
        }
        ring_raw_ = raw;
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_addr = (raw_addr + align_ - 1) & ~static_cast<uintptr_t>(align_ - 1);
        const size_t pad = static_cast<size_t>(aligned_addr - raw_addr);
        ring_host_ = static_cast<uint8_t*>(raw) + pad;
        ring_dev_ = static_cast<const uint8_t*>(dp) + pad;

        file_base_ = file_base;
        n_exp_ = n_exp;
        d_tab_ = d_tab;
        file_off_ = file_off;
        body_bytes_.resize(n);
        is_ssd_.assign(n, 0);
        for (size_t k = 0; k < n; ++k) {
            body_bytes_[k] = experts[k].body_bytes > 0 ? static_cast<uint32_t>(experts[k].body_bytes) : 0u;
            is_ssd_[k] = (tier[k] == 2) ? 1 : 0;
        }
        if (n > 0 && cudaMallocHost(reinterpret_cast<void**>(const_cast<uint8_t***>(&h_tab_pinned_)), n * sizeof(void*)) == cudaSuccess && h_tab_pinned_ != nullptr) {
            std::memcpy(h_tab_pinned_, initial_slabs.data(), n * sizeof(void*));
            h_tab_.clear();
        } else {
            h_tab_pinned_ = nullptr;
            (void) cudaGetLastError();
            h_tab_ = initial_slabs;
        }
        d_tab_shadow_ = initial_slabs;
        slot_owner_.assign(static_cast<size_t>(slots_), -1);
        slot_stamp_.assign(static_cast<size_t>(slots_), 0);
        slot_of_.assign(n, -1);
        seen_gen_.assign(static_cast<size_t>(std::max(n_exp, 1)), 0u);
        seen_epoch_ = 0u;
        miss_.reserve(static_cast<size_t>(std::max(n_exp, 1)));
        changed_.reserve(static_cast<size_t>(std::max(n_exp, 1)) * 2);
        tick_ = 0;
        return true;
    }

    bool stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) override {
        if (n_pairs <= 0 || slots_ <= 0) return true;
        if (d_ridx == nullptr) { err = "RO SSD tier: null routing pointer"; return false; }
        if (il < 0 || n_exp_ <= 0 || static_cast<size_t>(il) >= is_ssd_.size() / static_cast<size_t>(n_exp_)) {
            err = "RO SSD tier: layer index out of range";
            return false;
        }
        // Residency fast-path: skip D2H routing readback and GPU stream sync completely for layers
        // whose experts are already 100% resident in VRAM or pinned DDR5 RAM.
        if (static_cast<size_t>(il) < layer_has_ssd_.size() && layer_has_ssd_[static_cast<size_t>(il)] == 0u) {
            g_redundant_stage_layer_skips.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        if (static_cast<size_t>(n_pairs) > ridx_cap_) {
            if (ridx_host_) { cudaFreeHost(ridx_host_); ridx_host_ = nullptr; }
            const size_t next_cap = std::max<size_t>({static_cast<size_t>(n_pairs), ridx_cap_ * 2, 4096u});
            cudaError_t ae = cudaMallocHost(reinterpret_cast<void**>(&ridx_host_), next_cap * sizeof(int));
            if (ae != cudaSuccess || ridx_host_ == nullptr) {
                ridx_host_ = nullptr;
                ridx_cap_ = 0;
                err = cuda_err(ae, "RO SSD tier: pinned routing buffer");
                return false;
            }
            ridx_cap_ = next_cap;
        }
        cudaError_t e = cudaMemcpyAsync(ridx_host_, d_ridx, static_cast<size_t>(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) { err = cuda_err(e, "RO SSD tier: routing read-back"); return false; }

        ++tick_;
        if (++seen_epoch_ == 0u) {
            std::fill(seen_gen_.begin(), seen_gen_.end(), 0u);
            seen_epoch_ = 1u;
        }
        miss_.clear();
        const uint32_t layer_base = static_cast<uint32_t>(il) * static_cast<uint32_t>(n_exp_);
        for (int i = 0; i < n_pairs; ++i) {
            const int ex = ridx_host_[i];
            if (ex < 0 || ex >= n_exp_ || seen_gen_[static_cast<size_t>(ex)] == seen_epoch_) continue;
            seen_gen_[static_cast<size_t>(ex)] = seen_epoch_;
            const uint32_t k = layer_base + static_cast<uint32_t>(ex);
            if (!is_ssd_[k]) continue;
            const int sl = slot_of_[k];
            if (sl >= 0) slot_stamp_[static_cast<size_t>(sl)] = tick_;
            else miss_.push_back(k);
        }
        if (miss_.empty()) return true;

        const uint8_t** const h_tab_ptr = h_tab_pinned_ ? h_tab_pinned_ : h_tab_.data();
        changed_.clear();
        for (uint32_t k : miss_) {
            // Prefer an empty slot first; otherwise evict the least-recently-used slot (min slot_stamp_ != tick_)
            // to prevent thrashing and redundant SSD->RAM migrations for recently hit experts.
            int slot = -1;
            uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
            for (int c = 0; c < slots_; ++c) {
                const size_t cz = static_cast<size_t>(c);
                if (slot_stamp_[cz] == tick_) continue;
                if (slot_owner_[cz] < 0) {
                    slot = c;
                    break;
                }
                if (slot_stamp_[cz] < best_stamp) {
                    best_stamp = slot_stamp_[cz];
                    slot = c;
                }
            }
            if (slot < 0) { err = "RO SSD tier: more cold experts selected in one layer than ring slots"; return false; }
            const uint64_t read_len = (static_cast<uint64_t>(body_bytes_[k]) + align_ - 1) & ~static_cast<uint64_t>(align_ - 1);
            if (read_len > stride_ || read_len > std::numeric_limits<uint32_t>::max()) {
                err = "RO SSD tier: read length exceeds ring slot stride";
                return false;
            }
            const int32_t old = slot_owner_[static_cast<size_t>(slot)];
            const uint64_t old_stamp = slot_stamp_[static_cast<size_t>(slot)];
            uint8_t* dst_host = ring_host_ + static_cast<size_t>(slot) * stride_;
            const uint8_t* dst_dev = ring_dev_ + static_cast<size_t>(slot) * stride_;
            std::string serr;
            if (!df_.submit(file_base_ + file_off_[k], dst_host, static_cast<uint32_t>(read_len), static_cast<uint64_t>(slot), serr)) {
                slot_owner_[static_cast<size_t>(slot)] = old;
                slot_stamp_[static_cast<size_t>(slot)] = old_stamp;
                err = serr.empty() ? "RO SSD tier: direct read submit failed" : ("RO SSD tier: " + serr);
                return false;
            }
            if (old >= 0) {
                const size_t oz = static_cast<size_t>(old);
                slot_of_[oz] = -1;
                h_tab_ptr[oz] = nullptr;
                changed_.push_back(static_cast<uint32_t>(old));
            }
            slot_owner_[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
            slot_of_[k] = slot;
            slot_stamp_[static_cast<size_t>(slot)] = tick_;
            h_tab_ptr[k] = dst_dev;
            changed_.push_back(k);
        }

        size_t done = 0;
        platform::Completion comp[64];
        while (done < miss_.size()) {
            const int r = df_.wait(comp, 64, 20000);
            if (r <= 0) { err = "RO SSD tier: read timed out (20 s)"; return false; }
            for (int i = 0; i < r; ++i) {
                if (comp[i].tag == platform::DirectFile::WAKE_TAG) continue;
                const int slot = static_cast<int>(comp[i].tag);
                const int32_t owner = (slot >= 0 && slot < slots_) ? slot_owner_[static_cast<size_t>(slot)] : -1;
                if (!comp[i].ok || owner < 0 || comp[i].bytes < body_bytes_[static_cast<size_t>(owner)]) {
                    err = "RO SSD tier: direct read failed or returned short";
                    return false;
                }
                ++done;
            }
        }

        // RX 7800 XT (HIP): deduplicate, filter unchanged shadow pointers, and coalesce contiguous H2D slab-table updates.
        if (changed_.size() > 1) {
            std::sort(changed_.begin(), changed_.end());
            changed_.erase(std::unique(changed_.begin(), changed_.end()), changed_.end());
        }
        size_t write_idx = 0;
        for (size_t ci = 0; ci < changed_.size(); ++ci) {
            const uint32_t k = changed_[ci];
            if (h_tab_ptr[k] == d_tab_shadow_[k]) {
                g_redundant_slab_tab_updates_skipped.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            d_tab_shadow_[k] = h_tab_ptr[k];
            changed_[write_idx++] = k;
        }
        changed_.resize(write_idx);

        for (size_t ci = 0; ci < changed_.size(); ) {
            const uint32_t k0 = changed_[ci];
            size_t cj = ci + 1;
            while (cj < changed_.size() && changed_[cj] == k0 + static_cast<uint32_t>(cj - ci)) ++cj;
            e = cudaMemcpyAsync(d_tab_ + k0, h_tab_ptr + k0, (cj - ci) * sizeof(void*), cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) { err = cuda_err(e, "RO SSD tier: slab table update"); return false; }
            ci = cj;
        }
        return true;
    }

    int slots() const noexcept { return slots_; }
    size_t ring_bytes() const noexcept { return static_cast<size_t>(slots_) * stride_; }

private:
    platform::DirectFile df_;
    uint32_t align_ = 4096u;
    uint64_t file_base_ = 0;
    int n_exp_ = 0;
    int slots_ = 0;
    size_t stride_ = 0;
    void* ring_raw_ = nullptr;
    uint8_t* ring_host_ = nullptr;
    const uint8_t* ring_dev_ = nullptr;
    int* ridx_host_ = nullptr;
    size_t ridx_cap_ = 0;
    const uint8_t** d_tab_ = nullptr;
    const uint8_t** h_tab_pinned_ = nullptr;
    std::vector<uint64_t> file_off_;
    std::vector<uint32_t> body_bytes_;
    std::vector<uint8_t> is_ssd_;
    std::vector<uint8_t> layer_has_ssd_;
    std::vector<const uint8_t*> h_tab_;
    std::vector<const uint8_t*> d_tab_shadow_;
    std::vector<int32_t> slot_owner_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<int> slot_of_;
    std::vector<uint32_t> seen_gen_;
    uint32_t seen_epoch_ = 0u;
    std::vector<uint32_t> miss_;
    std::vector<uint32_t> changed_;
    uint64_t tick_ = 0;
};

struct TierResidencyRecord {
    std::string file_path;
    uint64_t sec4_offset = 0;
    uint64_t sec4_bytes = 0;
    int n_layers = 0;
    int n_exp = 0;
    int ssd_count = 0;
    const uint8_t* sec4_ptr = nullptr;
    const uint8_t* h_sec4_ptr = nullptr;
    const ExpertDesc* d_experts_ptr = nullptr;
    const uint8_t** slab_tab_ptr = nullptr;
    std::vector<uint8_t> tier;
};

struct RoSsdRegistry {
    std::mutex mu;
    std::unordered_map<const GpuModel*, std::unique_ptr<ReadOnlySsdStager>> by_model;
    std::unordered_map<const GpuModel*, TierResidencyRecord> residency_by_model;
};

RoSsdRegistry& ro_ssd_registry() {
    static RoSsdRegistry reg;
    return reg;
}

void install_ro_ssd_stager(GpuModel* m, std::unique_ptr<ReadOnlySsdStager> st) {
    auto& reg = ro_ssd_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_model.find(m);
    if (it != reg.by_model.end()) {
        it->second->release();
        reg.by_model.erase(it);
    }
    m->stager = st.get();
    reg.by_model.emplace(m, std::move(st));
}

bool residency_matches(const GpuModel* m,
                       const std::string& file_path,
                       uint64_t sec4_offset,
                       uint64_t sec4_bytes,
                       int n_layers,
                       int n_exp,
                       const std::vector<uint8_t>& tier,
                       int ssd_count,
                       const uint8_t* cur_sec4,
                       const uint8_t* cur_h_sec4,
                       const ExpertDesc* cur_d_experts,
                       const uint8_t** cur_slab_tab) {
    auto& reg = ro_ssd_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.residency_by_model.find(m);
    if (it == reg.residency_by_model.end()) return false;
    const TierResidencyRecord& rec = it->second;
    if (rec.file_path != file_path || rec.sec4_offset != sec4_offset || rec.sec4_bytes != sec4_bytes ||
        rec.n_layers != n_layers || rec.n_exp != n_exp || rec.ssd_count != ssd_count) {
        return false;
    }
    if (rec.sec4_ptr != cur_sec4 || rec.h_sec4_ptr != cur_h_sec4 ||
        rec.d_experts_ptr != cur_d_experts || rec.slab_tab_ptr != cur_slab_tab) {
        return false;
    }
    if (cur_d_experts == nullptr || cur_slab_tab == nullptr) return false;
    if (ssd_count > 0 && m->stager == nullptr) return false;
    return rec.tier == tier;
}

void record_residency(const GpuModel* m, TierResidencyRecord rec) {
    auto& reg = ro_ssd_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.residency_by_model[m] = std::move(rec);
}
}  // namespace

void clear_ro_ssd_stager(GpuModel* m) {
    auto& reg = ro_ssd_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_model.find(m);
    if (it != reg.by_model.end()) {
        if (m->stager == it->second.get()) m->stager = nullptr;
        it->second->release();
        reg.by_model.erase(it);
    }
    reg.residency_by_model.erase(m);
}

TierTransferStats q4_tier_transfer_stats() noexcept {
    TierTransferStats st{};
    st.redundant_load_skips = g_redundant_load_skips.load(std::memory_order_relaxed);
    st.redundant_load_bytes_saved = g_redundant_load_bytes_saved.load(std::memory_order_relaxed);
    st.redundant_stage_layer_skips = g_redundant_stage_layer_skips.load(std::memory_order_relaxed);
    st.redundant_slab_tab_updates_skipped = g_redundant_slab_tab_updates_skipped.load(std::memory_order_relaxed);
    st.direct_host_window_reads = g_direct_host_window_reads.load(std::memory_order_relaxed);
    return st;
}

uint64_t q4_free_device_bytes(int device, uint64_t* total_bytes, bool* integrated) {
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        if (total_bytes) *total_bytes = 0;
        if (integrated) *integrated = false;
        return 0;
    }
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
        (void) cudaGetLastError();
        fr = 0;
        tot = 0;
    }
    const bool integ = tier_device_integrated(device);
    if (total_bytes) *total_bytes = tot;
    if (integrated) *integrated = integ;
    if (integ) {   // unified memory: the page cache of the model file is reclaimable but cudaMemGetInfo counts it as used
        const uint64_t avail = static_cast<uint64_t>(strata::platform::host_avail_ram_bytes());
        if (avail > 0) {
            const uint64_t os = 6ull << 30;
            if (total_bytes) *total_bytes = std::max<uint64_t>(*total_bytes, avail);
            return avail > os ? avail - os : 0;
        }
    }
    return fr;
}

bool GpuModel::load_experts(const Q4File& f, const ExpertPlan& plan, std::string& err) {
    if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::string d_err;
    if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }
    if (cfg.n_layers <= 0 || cfg.n_exp <= 0) { err = "invalid model layer/expert dimensions"; return false; }
    const size_t n = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_exp);
    std::vector<ExpertDesc> next_experts(n, ExpertDesc{});
    std::vector<uint64_t> file_off(n);   // offset inside Section 4
    std::vector<uint64_t> slab_bytes(n, 0);
    uint64_t total = 0;
    uint64_t max_slab_bytes = 0;
    int next_min_code = min_code;
    bool next_has_code[16];
    std::memcpy(next_has_code, has_code, sizeof(next_has_code));
    for (int il = 0; il < cfg.n_layers; ++il)
        for (int eid = 0; eid < cfg.n_exp; ++eid) {
            const auto& en = f.expert(il, eid);
            ExpertDesc d;
            d.off = en.body_offset;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            if (en.dn_offset > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                en.body_bytes > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                err = "expert slab size exceeds 32-bit descriptor range";
                return false;
            }
            d.dn_off = static_cast<int>(en.dn_offset);
            d.body_bytes = static_cast<int>(en.body_bytes);
            const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
            next_experts[k] = d;
            file_off[k] = en.body_offset;
            slab_bytes[k] = en.body_bytes;
            total += en.body_bytes;
            if (en.body_bytes > 0) {
                max_slab_bytes = std::max<uint64_t>(max_slab_bytes, en.body_bytes);
            }
            next_min_code = std::min({next_min_code, d.gu_code, d.dn_code});
            next_has_code[d.gu_code & 15] = next_has_code[d.dn_code & 15] = true;
        }
    if (total != f.section_bytes(4)) { err = "expert bytes do not add up to Section 4"; return false; }

    // ---- Tier 1 (VRAM) budget: enforce dynamic HIP safe cap (even when vram_frac >= 0), metadata table overhead,
    // and single-GPU 16 GiB headroom via compute_effective_vram_budget().
    uint64_t tot_vram = 0;
    bool integ = false;
    uint64_t free_vram = q4_free_device_bytes(device_, &tot_vram, &integ);
    const uint64_t table_overhead = static_cast<uint64_t>(n) * (sizeof(ExpertDesc) + sizeof(void*));
    const uint64_t reclaimable_vram = (sec4_ ? expert_vram_bytes : 0ull) +
                                      (d_experts ? static_cast<uint64_t>(experts.size()) * sizeof(ExpertDesc) : 0ull) +
                                      (slab_tab_ ? static_cast<uint64_t>(experts.size()) * sizeof(void*) : 0ull);
    const uint64_t effective_free = tot_vram > 0
        ? std::min<uint64_t>(tot_vram, free_vram + reclaimable_vram)
        : (free_vram + reclaimable_vram);

    TierBudgetConfig bcfg;
    bcfg.total_expert_bytes = total;
    bcfg.requested_budget = plan.vram_budget;
    bcfg.vram_frac = plan.vram_frac;
    bcfg.free_vram_bytes = effective_free;
    bcfg.total_vram_bytes = tot_vram;
    bcfg.safe_cap_mib = tier_hip_safe_cap_mib();
    bcfg.headroom_mib = tier_vram_headroom_mib();
    bcfg.table_overhead_bytes = table_overhead;
    bcfg.integrated = integ;
    const uint64_t budget = compute_effective_vram_budget(bcfg);

    // ---- Tier 2 (zero-copy pinned DDR5 RAM) & optional Tier 3 (Read-Only SSD, STRATA_Q4_RO_SSD_TIER=1)
    uint64_t ram_budget = 0;
    uint64_t pinned_cap = 0;
    const int ring_slots = tier_ro_ssd_ring_slots();
    const bool allow_ro_ssd = tier_ro_ssd_enabled() && !f.path().empty();
    if (allow_ro_ssd) {
        const uint64_t env_ram_mib = tier_ram_budget_mib();
        ram_budget = env_ram_mib > 0 ? (env_ram_mib << 20) : tier_auto_ram_budget_bytes();
        const uint64_t ring_reserve = static_cast<uint64_t>(ring_slots) * ((max_slab_bytes + 4095ull) & ~4095ull);
        if (ram_budget > 0) {
            pinned_cap = ram_budget > ring_reserve ? (ram_budget - ring_reserve) : 0ull;
        }
    }

    // tier[k]: 0 = VRAM, 1 = zero-copy pinned DDR5 RAM, 2 = Read-Only SSD (0 B writes)
    std::vector<uint8_t> tier;
    const TierPlacementSummary placement = plan_expert_tiers(slab_bytes, plan.order, budget, pinned_cap, allow_ro_ssd, tier);
    const uint64_t vram_bytes = placement.vram_bytes;
    const uint64_t host_bytes = placement.host_bytes;
    const uint64_t ssd_bytes = placement.ssd_bytes;
    const uint64_t max_ssd_slab = placement.max_ssd_slab_bytes;
    const int ssd_count = placement.ssd_count;
    const uint64_t base = f.section_offset(4);

    // ---- Redundant migration guard: if this exact file & tier placement is already resident in VRAM/RAM,
    // skip disk I/O, reallocation, and PCIe H2D transfers completely (0 B copied).
    if (residency_matches(this, f.path(), base, total, cfg.n_layers, cfg.n_exp, tier, ssd_count,
                          sec4_, h_sec4_, d_experts, slab_tab_)) {
        g_redundant_load_skips.fetch_add(1u, std::memory_order_relaxed);
        g_redundant_load_bytes_saved.fetch_add(vram_bytes + host_bytes, std::memory_order_relaxed);
        return true;
    }

    // Release any prior expert pools/tables BEFORE allocating new ones to prevent 2x VRAM peak on 16 GiB RX 7800 XT.
    clear_ro_ssd_stager(this);
    if (sec4_) { cudaFree(sec4_); sec4_ = nullptr; }
    if (d_experts) { cudaFree(d_experts); d_experts = nullptr; }
    if (slab_tab_) { cudaFree(const_cast<uint8_t**>(slab_tab_)); slab_tab_ = nullptr; }
    if (h_sec4_) { cudaFreeHost(h_sec4_); h_sec4_ = nullptr; }
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    expert_vram_bytes = 0;
    expert_host_bytes = 0;
    experts_vram = 0;
    experts_host = 0;

    experts = std::move(next_experts);
    min_code = next_min_code;
    std::memcpy(has_code, next_has_code, sizeof(has_code));
    expert_in_vram.assign(n, 0);
    for (size_t k = 0; k < n; ++k) {
        if (tier[k] == 0) expert_in_vram[k] = 1;
    }

    // ---- pool and pinned block; placement in file order so that neighbouring slabs of one tier are contiguous
    std::vector<uint32_t> by_file(n);
    std::iota(by_file.begin(), by_file.end(), 0u);
    std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });
    std::vector<uint64_t> pos(n, 0);   // offset inside the pool (VRAM or host) the slab goes to
    {
        uint64_t pv = 0, ph = 0;
        for (uint32_t k : by_file) {
            if (tier[k] == 0) { pos[k] = pv; pv += experts[k].body_bytes; }
            else if (tier[k] == 1) { pos[k] = ph; ph += experts[k].body_bytes; }
        }
    }

    auto rollback_pools = [&]() {
        clear_ro_ssd_stager(this);
        if (sec4_) { cudaFree(sec4_); sec4_ = nullptr; }
        if (d_experts) { cudaFree(d_experts); d_experts = nullptr; }
        if (slab_tab_) { cudaFree(const_cast<uint8_t**>(slab_tab_)); slab_tab_ = nullptr; }
        if (h_sec4_) { cudaFreeHost(h_sec4_); h_sec4_ = nullptr; }
        d_sec4 = nullptr;
        d_slab_ptrs = nullptr;
    };

    cudaError_t e = cudaSuccess;
    uint8_t* h_dev = nullptr;   // the zero-copy device-side address of the pinned DDR5 block
    if (vram_bytes) {
        e = cudaMalloc(reinterpret_cast<void**>(&sec4_), static_cast<size_t>(vram_bytes));
        if (e != cudaSuccess) {
            rollback_pools();
            err = cuda_err(e, "cudaMalloc (expert pool, " + std::to_string(vram_bytes >> 20) + " MiB)");
            return false;
        }
    }
    if (host_bytes) {
        void* hp = nullptr;
        e = cudaHostAlloc(&hp, static_cast<size_t>(host_bytes), cudaHostAllocPortable | cudaHostAllocMapped);
        if (e != cudaSuccess || hp == nullptr) {
            rollback_pools();
            err = cuda_err(e, "cudaHostAlloc (pinned experts, " + std::to_string(host_bytes >> 20) + " MiB)");
            return false;
        }
        h_sec4_ = static_cast<uint8_t*>(hp);
        void* dp = nullptr;
        e = cudaHostGetDevicePointer(&dp, hp, 0);
        if (e != cudaSuccess || dp == nullptr) {
            rollback_pools();
            err = cuda_err(e, "cudaHostGetDevicePointer");
            return false;
        }
        h_dev = static_cast<uint8_t*>(dp);
    }

    cudaStream_t xfer_stream = nullptr;
    if (cudaStreamCreateWithFlags(&xfer_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        xfer_stream = nullptr;
    }
    auto destroy_xfer = [&](bool sync_first = true) {
        if (xfer_stream != nullptr) {
            if (sync_first) (void) cudaStreamSynchronize(xfer_stream);
            cudaStreamDestroy(xfer_stream);
            xfer_stream = nullptr;
        }
    };

    // ---- read Section 4 in file order: direct read into h_sec4_ when vram_bytes == 0 (0 B staging RAM, 0 extra memcpy),
    // otherwise right-sized pinned staging (1x or 2x up to 32 MiB) to overlap disk I/O with async PCIe H2D DMA,
    // while host-only windows read directly into h_sec4_ with zero staging memcpy.
    if (vram_bytes == 0 && host_bytes > 0) {
        constexpr uint64_t kMaxDirectChunk = kStage / 2;
        size_t i = 0;
        while (i < n) {
            if (tier[by_file[i]] != 1) { ++i; continue; }
            const uint32_t k0 = by_file[i];
            const uint64_t w0 = file_off[k0];
            uint64_t len = static_cast<uint64_t>(experts[k0].body_bytes);
            size_t j = i + 1;
            while (j < n && tier[by_file[j]] == 1 && file_off[by_file[j]] == w0 + len &&
                   len + static_cast<uint64_t>(experts[by_file[j]].body_bytes) <= kMaxDirectChunk) {
                len += static_cast<uint64_t>(experts[by_file[j]].body_bytes);
                ++j;
            }
            if (!f.reader().read_at(base + w0, h_sec4_ + pos[k0], static_cast<size_t>(len), err)) {
                destroy_xfer();
                rollback_pools();
                return false;
            }
            g_direct_host_window_reads.fetch_add(1u, std::memory_order_relaxed);
            i = j;
        }
    } else if (vram_bytes > 0) {
        const size_t half_stage = static_cast<size_t>(std::min<uint64_t>(kStage / 2, std::max<uint64_t>(max_slab_bytes, vram_bytes)));
        const int n_stage_bufs = (vram_bytes > half_stage) ? 2 : 1;
        void* st = nullptr;
        e = cudaMallocHost(&st, half_stage * static_cast<size_t>(n_stage_bufs));
        if (e != cudaSuccess || st == nullptr) {
            destroy_xfer();
            rollback_pools();
            err = cuda_err(e, "cudaMallocHost (stage)");
            return false;
        }
        uint8_t* stages[2] = {
            static_cast<uint8_t*>(st),
            static_cast<uint8_t*>(st) + (n_stage_bufs > 1 ? half_stage : 0u)
        };
        cudaEvent_t ev[2] = { nullptr, nullptr };
        bool ev_armed[2] = { false, false };
        cudaError_t ee = cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
        if (ee == cudaSuccess && n_stage_bufs > 1) {
            ee = cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);
        }
        if (ee != cudaSuccess) {
            if (ev[0]) cudaEventDestroy(ev[0]);
            if (ev[1]) cudaEventDestroy(ev[1]);
            cudaFreeHost(st);
            destroy_xfer();
            rollback_pools();
            err = cuda_err(ee, "cudaEventCreateWithFlags (stage)");
            return false;
        }
        int buf = 0;
#if defined(__HIP_PLATFORM_AMD__)
        namespace w10_sdma = strata::kernels::w10_gpu_flag_sync_sdma_q8;
        static_assert(w10_sdma::kScratchBytes == 0u && w10_sdma::kCaptureAllocBytes == 0u &&
                      w10_sdma::kExtraLdsBytes == 0u && w10_sdma::kWaveSize == 32,
                      "gfx1101 W10 SDMA flag-sync invariant violated");
        // Removed dead W10 SDMA bridge probe.
#endif
        size_t i = 0;
        bool ok = true;
        while (i < n && ok) {
            if (tier[by_file[i]] == 2) { ++i; continue; }   // RO-SSD tier: streamed on demand, 0 startup read
            const uint64_t w0 = file_off[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0;
            bool window_has_vram = false;
            while (j < n && tier[by_file[j]] != 2 && file_off[by_file[j]] == w1 && w1 + experts[by_file[j]].body_bytes - w0 <= half_stage) {
                if (tier[by_file[j]] == 0) window_has_vram = true;
                w1 += experts[by_file[j]].body_bytes;
                ++j;
            }
            if (j == i) { err = "slab larger than the staging window"; ok = false; break; }

            // Host-only contiguous window: read directly into h_sec4_ with zero staging buffer wait and zero memcpy.
            if (!window_has_vram) {
                const uint32_t k0 = by_file[i];
                if (!f.reader().read_at(base + w0, h_sec4_ + pos[k0], static_cast<size_t>(w1 - w0), err)) {
                    ok = false;
                    break;
                }
                g_direct_host_window_reads.fetch_add(1u, std::memory_order_relaxed);
                i = j;
                continue;
            }

            if (ev_armed[buf]) {
                e = cudaEventSynchronize(ev[buf]);
                ev_armed[buf] = false;
                if (e != cudaSuccess) { err = cuda_err(e, "cudaEventSynchronize (stage)"); ok = false; break; }
            }
            uint8_t* stage = stages[buf];
            if (!f.reader().read_at(base + w0, stage, static_cast<size_t>(w1 - w0), err)) { ok = false; break; }
            // consecutive slabs of the same tier in the window are one contiguous copy
            bool any_h2d = false;
            size_t a = i;
            while (a < j) {
                const uint32_t k = by_file[a];
                const uint8_t tk = tier[k];
                size_t b = a + 1;
                uint64_t len = experts[k].body_bytes;
                while (b < j && tier[by_file[b]] == tk) { len += experts[by_file[b]].body_bytes; ++b; }
                if (tk == 0) {
                    e = cudaMemcpyAsync(sec4_ + pos[k], stage + (file_off[k] - w0), static_cast<size_t>(len), cudaMemcpyHostToDevice, xfer_stream);
                    if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpyAsync H2D (experts)"); ok = false; break; }
                    any_h2d = true;
                } else {
                    std::memcpy(h_sec4_ + pos[k], stage + (file_off[k] - w0), static_cast<size_t>(len));
                }
                a = b;
            }
            if (any_h2d && ok) {
                e = cudaEventRecord(ev[buf], xfer_stream);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaEventRecord (stage)"); ok = false; break; }
                ev_armed[buf] = true;
                if (n_stage_bufs > 1) buf ^= 1;
            }
            i = j;
        }
        for (int b = 0; b < n_stage_bufs; ++b) {
            if (ev_armed[b]) {
                e = cudaEventSynchronize(ev[b]);
                if (e != cudaSuccess && ok) {
                    err = cuda_err(e, "cudaEventSynchronize (final stage)");
                    ok = false;
                }
            }
            if (ev[b]) cudaEventDestroy(ev[b]);
        }
        // In particular, a failed event record can leave DMA queued without an
        // armed event. Drain that stream before releasing its pinned source.
        // The successful path already retired both events; no extra wait.
        if (!ok) destroy_xfer();
        cudaFreeHost(st);
        if (!ok) { rollback_pools(); return false; }
    }

    // ---- tables
    std::vector<const uint8_t*> slabs(n, nullptr);
    for (size_t k = 0; k < n; ++k) {
        if (tier[k] == 0) slabs[k] = sec4_ + pos[k];
        else if (tier[k] == 1) slabs[k] = h_dev + pos[k];
    }
    e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
    if (e == cudaSuccess) e = cudaMemcpyAsync(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice, xfer_stream);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
    if (e == cudaSuccess) e = cudaMemcpyAsync(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice, xfer_stream);
    if (e != cudaSuccess) { destroy_xfer(); rollback_pools(); err = cuda_err(e, "expert tables"); return false; }

    if (ssd_count > 0) {
        auto ro_stager = std::make_unique<ReadOnlySsdStager>();
        if (!ro_stager->init(f.path(), base, cfg.n_exp, ring_slots, max_ssd_slab, experts, file_off, tier, slabs, slab_tab_, err)) {
            destroy_xfer();
            rollback_pools();
            return false;
        }
        const int actual_slots = ro_stager->slots();
        const double ring_mib = ro_stager->ring_bytes() / 1048576.0;
        install_ro_ssd_stager(this, std::move(ro_stager));
        std::printf("q4lite tier: %d experts (%.1f %%, %.2f GiB) on read-only SSD (0 B writes, RAM budget %llu MiB, %d-slot / %.1f MiB pinned ring)\n",
                    ssd_count, 100.0 * ssd_count / static_cast<double>(n), ssd_bytes / 1073741824.0,
                    static_cast<unsigned long long>(ram_budget >> 20), actual_slots, ring_mib);
    }

    d_slab_ptrs = slab_tab_;
    d_sec4 = sec4_ ? sec4_ : (h_dev ? h_dev : reinterpret_cast<const uint8_t*>(slab_tab_));   // kernels address slabs through slab_ptrs; this only has to be non-null
    e = cudaStreamSynchronize(xfer_stream);
    destroy_xfer(false);
    if (e != cudaSuccess) {
        rollback_pools();
        expert_bytes = expert_vram_bytes = expert_host_bytes = 0;
        experts_vram = experts_host = 0;
        expert_in_vram.clear();
        experts.clear();
        err = cuda_err(e, "cudaStreamSynchronize (load_experts)");
        return false;
    }
    expert_bytes = total;
    expert_vram_bytes = vram_bytes;
    expert_host_bytes = host_bytes;
    experts_vram = placement.vram_count;
    experts_host = static_cast<int>(n) - experts_vram;

    TierResidencyRecord rec;
    rec.file_path = f.path();
    rec.sec4_offset = base;
    rec.sec4_bytes = total;
    rec.n_layers = cfg.n_layers;
    rec.n_exp = cfg.n_exp;
    rec.ssd_count = ssd_count;
    rec.sec4_ptr = sec4_;
    rec.h_sec4_ptr = h_sec4_;
    rec.d_experts_ptr = d_experts;
    rec.slab_tab_ptr = slab_tab_;
    rec.tier = std::move(tier);
    record_residency(this, std::move(rec));

    load_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite
