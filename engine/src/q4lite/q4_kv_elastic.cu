// src/q4lite/q4_kv_elastic.cu - see q4_kv_elastic.hpp.
// Optimized for AMD RX 7800 XT (gfx1101, ROCm 10.2 HIP) + CUDA dual-GPU compatibility: O(1) cached capacity queries,
// zero per-growth/per-shrink heap allocations, and live dynamic STRATA_Q4_ELASTIC_KEEP env toggle.
#include "q4_kv_elastic.hpp"
#include "q4_env.hpp"

#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace strata::q4lite {

namespace {
constexpr uint64_t kDriverKeepBytes = 1ull << 30;   // free card memory the KV growth leaves alone (graphs, scratch, driver)
}

struct KvElastic::Impl {
    struct P {
        core::VmmRange range;
        uint64_t per_cell = 0, full = 0;
        int64_t total_chunks = 0, mapped = 0, init_chunks = 0;
        int64_t chunks_for(int64_t cells, uint64_t gran) const noexcept {
            const uint64_t b = static_cast<uint64_t>(cells > 0 ? cells : 0) * per_cell;
            return std::min<int64_t>(total_chunks, static_cast<int64_t>((b + gran - 1) / gran));
        }
    };
    std::vector<std::unique_ptr<P>> pools;
    std::vector<unsigned long long> h_scratch;   // reused across ensure() / shrink_to_initial() to avoid per-growth heap allocs
    uint64_t gran = 0;
    int64_t cached_cells = 0;
    uint64_t cached_mapped_bytes = 0;
    uint64_t cached_full_bytes = 0;

    void recompute_stats() noexcept {
        int64_t m = INT64_MAX;
        uint64_t mb = 0, fb = 0;
        for (const auto& q : pools) {
            if (q->per_cell) m = std::min<int64_t>(m, static_cast<int64_t>(static_cast<uint64_t>(q->mapped) * gran / q->per_cell));
            mb += static_cast<uint64_t>(q->mapped) * gran;
            fb += static_cast<uint64_t>(q->total_chunks) * gran;
        }
        cached_cells = (m == INT64_MAX) ? 0 : m;
        cached_mapped_bytes = mb;
        cached_full_bytes = fb;
    }
};

KvElastic::KvElastic() : p_(new Impl) {}
KvElastic::~KvElastic() { release(); delete p_; }

void KvElastic::release() {
    if (!p_) return;
    if (!p_->pools.empty()) {
        cudaDeviceSynchronize();
        p_->pools.clear();      // VmmRange::release frees every chunk it still holds
    }
    p_->cached_cells = 0;
    p_->cached_mapped_bytes = 0;
    p_->cached_full_bytes = 0;
}

bool KvElastic::init(const std::vector<Pool>& pools, int64_t init_cells, std::string& err) {
    release();
    Impl& I = *p_;
    if (!core::vmm_available()) { err = "elastic KV needs the driver's virtual memory API: not available"; return false; }
    I.gran = core::vmm_granularity();
    if (I.gran == 0) { err = "elastic KV: invalid VMM granularity"; return false; }
    I.pools.reserve(pools.size());
    for (const Pool& sp : pools) {
        auto q = std::make_unique<Impl::P>();
        q->per_cell = sp.per_cell;
        q->full = sp.full;
        q->total_chunks = static_cast<int64_t>((sp.full + I.gran - 1) / I.gran);
        if (!q->range.reserve(static_cast<uint64_t>(q->total_chunks) * I.gran)) { err = "could not reserve a KV address range"; I.pools.clear(); I.recompute_stats(); return false; }
        q->init_chunks = std::max<int64_t>(1, q->chunks_for(init_cells, I.gran));
        I.pools.push_back(std::move(q));
    }
    I.recompute_stats();
    return ensure(init_cells, err);
}

uint8_t* KvElastic::pool(int i) const {
    if (!p_ || i < 0 || static_cast<size_t>(i) >= p_->pools.size()) return nullptr;
    return p_->pools[static_cast<size_t>(i)]->range.base();
}

int64_t KvElastic::cells_mapped() const { return p_->cached_cells; }
uint64_t KvElastic::mapped_bytes() const { return p_->cached_mapped_bytes; }
uint64_t KvElastic::full_bytes_total() const { return p_->cached_full_bytes; }

bool KvElastic::ensure(int64_t cells, std::string& err) {
    Impl& I = *p_;
    if (__builtin_expect(cells <= I.cached_cells && !I.pools.empty(), 1)) return true;
    int64_t total_delta = 0, from_driver = 0;
    for (const auto& q : I.pools) total_delta += std::max<int64_t>(0, q->chunks_for(cells, I.gran) - q->mapped);
    if (total_delta == 0) { I.recompute_stats(); return true; }
    auto& h = I.h_scratch;
    h.clear();
    if (h.capacity() < static_cast<size_t>(total_delta)) h.reserve(static_cast<size_t>(total_delta));
    if (src_) {
        // free card memory first (a big card holds every expert and still has room: Compact at 1M context needs 11.5 GiB of KV, its experts are 8.2 GiB), keeping 1 GiB for what the
        // run allocates later; only the rest comes out of the expert prefix (the cards with less than that spare behave exactly as before)
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > kDriverKeepBytes) {
            const int64_t can = static_cast<int64_t>((fr - kDriverKeepBytes) / I.gran);
            for (int64_t i = 0, n = std::min<int64_t>(total_delta, can); i < n; ++i) {
                const unsigned long long c = core::vmm_chunk_new();
                if (!c) break;
                h.push_back(c);
            }
        }
        from_driver = static_cast<int64_t>(h.size());
        const int64_t rest = total_delta - from_driver;
        if (rest > 0 && !src_->take(rest, h)) {
            for (auto x : h) core::vmm_chunk_free(x);
            err = "the KV cannot grow to " + std::to_string(cells) + " cells: no expert chunk left to give (the card is too small for this context)";
            return false;
        }
    } else {
        for (int64_t i = 0; i < total_delta; ++i) {
            const unsigned long long c = core::vmm_chunk_new();
            if (!c) { for (auto x : h) core::vmm_chunk_free(x); err = "the KV cannot grow to " + std::to_string(cells) + " cells: out of device memory"; return false; }
            h.push_back(c);
        }
    }
    size_t k = 0;
    for (auto& q : I.pools) {
        const int64_t need = q->chunks_for(cells, I.gran);
        if (need <= q->mapped) continue;
        const size_t k_before = k;
        if (!q->range.map_range(q->mapped, need, [&] { return k < h.size() ? h[k++] : 0ull; })) {
            std::vector<unsigned long long> freed;
            for (int64_t i = q->mapped; i < need; ++i) {
                if (const unsigned long long uh = q->range.unmap(i)) {
                    freed.push_back(uh);
                    core::vmm_chunk_free(uh);
                }
            }
            for (size_t j = k_before; j < k; ++j) {
                if (std::find(freed.begin(), freed.end(), h[j]) == freed.end()) core::vmm_chunk_free(h[j]);
            }
            for (size_t j = k; j < h.size(); ++j) core::vmm_chunk_free(h[j]);   // the chunks not handed to a range yet
            h.clear();
            I.recompute_stats();
            err = "the KV could not map its chunks";
            return false;
        }
        q->mapped = need;
    }
    for (size_t j = k; j < h.size(); ++j) core::vmm_chunk_free(h[j]);
    h.clear();
    I.recompute_stats();
    {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("the card reports ") + cudaGetErrorString(se) + " after the KV mapped its chunks"; return false; }
    }
    if (src_) std::fprintf(stderr, "q4lite elastic: KV grows to %lld cells (%lld chunks from free card memory, %lld taken from the experts)\n", static_cast<long long>(cells), static_cast<long long>(from_driver),
                           static_cast<long long>(total_delta - from_driver));
    return true;
}

void KvElastic::shrink_to_initial() {
    Impl& I = *p_;
#if defined(STRATA_USE_HIP)
    // HIP, #7884: when a context ends the grown KV chunks used to go back to the expert range (src_->give: hipMemMap of the chunk under the experts again).  On the ROCm 7.13 runtime of the hip-rx6000 and hip-rx9070 packages
    // (also 7.10 and 7.12 on gfx103x) the first device operation after that remap faults (illegal memory access, the next request dies).  The chunks now STAY mapped as KV: nothing is handed back and nothing is
    // remapped under the experts, the next growth reuses them, and the experts the KV took stay in pinned RAM (bounded by the largest context used, not by the number of requests).
    // STRATA_Q4_ELASTIC_KEEP=0 restores the hand-back dynamically (a runtime without the fault, e.g. ROCm 10.2).
    if (src_ && env_default_on("STRATA_Q4_ELASTIC_KEEP")) return;
#endif
    bool any = false;
    for (const auto& q : I.pools) any = any || q->mapped > q->init_chunks;
    if (!any) return;
    cudaDeviceSynchronize();
    auto& back = I.h_scratch;
    back.clear();
    for (auto& q : I.pools) {
        for (int64_t i = q->mapped - 1; i >= q->init_chunks; --i) {
            const unsigned long long h = q->range.unmap(i);
            if (h) back.push_back(h);
        }
        q->mapped = std::min(q->mapped, q->init_chunks);
    }
    I.recompute_stats();
    if (src_) src_->give(back);
    else for (auto h : back) core::vmm_chunk_free(h);
}

std::string KvElastic::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "kv: %.2f of %.2f GiB mapped under %d pools (virtual, grows with the context)", mapped_bytes() / 1073741824.0, full_bytes_total() / 1073741824.0, static_cast<int>(p_->pools.size()));
    return b;
}

}  // namespace strata::q4lite
