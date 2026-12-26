// src/q4lite/q4_kv_elastic.cu - see q4_kv_elastic.hpp.
// Optimized for AMD RX 7800 XT (gfx1101, ROCm 10.2 HIP) + CUDA dual-GPU compatibility: O(1) cached capacity queries,
// zero per-growth/per-shrink heap allocations, active-range-only zero/copy (no unused tail memset/memcpy),
// and live dynamic STRATA_Q4_ELASTIC_KEEP / STRATA_KV_ELASTIC_TRIM env toggles.
#include "q4_kv_elastic.hpp"
#include "q4_env.hpp"

#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/gfx1101_kv_k5v4_flash_decode.cuh"
#include "../kernels/hip/gfx1101_kv_k8v4_hadamard.cuh"
#include "swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp"
#endif

namespace strata::q4lite {

namespace {
constexpr uint64_t kDriverKeepBytes = 1ull << 30;   // free card memory the KV growth leaves alone (graphs, scratch, driver)

#if defined(__HIP_PLATFORM_AMD__)
static inline void kv_elastic_gfx1101_hook_once(int64_t cells) noexcept {
    namespace fd = strata::kernels::hip_k5v4::flash_decode;
    namespace k8 = strata::kernels::hip_k8v4;
    namespace qsa = strata::q4lite::swift_rdna3_asm_qsa_k5v4_w6;
    static_assert(qsa::kScratchBytes == 0 && qsa::kLdsBytes == 0, "qsa k5v4 w6 must be 0 B scratch/LDS");
    static_assert(fd::kWaveSize == 32 && k8::kWaveSize == 32, "gfx1101 KV headers require Wave32");
    static bool s_logged = false;
    if (s_logged) return;
    s_logged = true;
    if (env_is_one("STRATA_SWIFT_TELEMETRY")) {
        const bool qsa_on = qsa::swift_rdna3_asm_qsa_k5v4_w6_enabled();
        const int k8_splits = k8::compute_gfx1101_splits(static_cast<int>(cells > 0 ? cells : 1), 32);
        std::fprintf(stderr,
                     "[q4_kv_elastic] k5v4_sink=%d k8v4_splits=%d qsa_k5v4_w6=%d SCR=0B STRATA_KV_FP8=0\n",
                     fd::kDefaultSinkTokens, k8_splits, qsa_on ? 1 : 0);
    }
}
#endif
}

struct KvElastic::Impl {
    struct P {
        core::VmmRange range;
        uint64_t per_cell = 0, full = 0;
        int64_t total_chunks = 0, mapped = 0, init_chunks = 0;
        int64_t chunks_for(int64_t cells, uint64_t gran) const noexcept {
            if (cells <= 0 || per_cell == 0 || gran == 0) return 0;
            const uint64_t uc = static_cast<uint64_t>(cells);
            if (uc > std::numeric_limits<uint64_t>::max() / per_cell) return total_chunks;
            const uint64_t b = uc * per_cell;
            const uint64_t chunks = (b > std::numeric_limits<uint64_t>::max() - (gran - 1))
                                        ? (b / gran + 1ULL)
                                        : ((b + gran - 1) / gran);
            return std::min<int64_t>(total_chunks, static_cast<int64_t>(std::min<uint64_t>(chunks, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))));
        }
    };
    std::vector<std::unique_ptr<P>> pools;
    std::vector<unsigned long long> h_scratch;   // reused across ensure() / shrink_to_initial() / trim_to_fit() to avoid per-growth heap allocs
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

    uint64_t reclaim_above(int64_t target_cells, ChunkPool* src) {
        if (pools.empty() || gran == 0) return 0;
        bool any = false;
        for (const auto& q : pools) {
            const int64_t keep = std::max<int64_t>(q->init_chunks, q->chunks_for(target_cells, gran));
            if (q->mapped > keep) {
                any = true;
                break;
            }
        }
        if (!any) return 0;
        cudaDeviceSynchronize();
        auto& back = h_scratch;
        back.clear();
        for (auto& q : pools) {
            const int64_t keep = std::max<int64_t>(q->init_chunks, q->chunks_for(target_cells, gran));
            for (int64_t i = q->mapped - 1; i >= keep; --i) {
                const unsigned long long h = q->range.unmap(i);
                if (h) back.push_back(h);
            }
            q->mapped = std::min(q->mapped, keep);
        }
        const uint64_t reclaimed_bytes = static_cast<uint64_t>(back.size()) * gran;
        recompute_stats();
        if (src) src->give(back);
        else for (auto h : back) core::vmm_chunk_free(h);
        back.clear();
        return reclaimed_bytes;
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
        const uint64_t full_chunks = (sp.full > std::numeric_limits<uint64_t>::max() - (I.gran - 1))
                                         ? (sp.full / I.gran + 1ULL)
                                         : ((sp.full + I.gran - 1) / I.gran);
        q->total_chunks = static_cast<int64_t>(std::min<uint64_t>(full_chunks, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
        if (!q->range.reserve(static_cast<uint64_t>(q->total_chunks) * I.gran)) { err = "could not reserve a KV address range"; I.pools.clear(); I.recompute_stats(); return false; }
        q->init_chunks = std::max<int64_t>(1, q->chunks_for(init_cells, I.gran));
        I.pools.push_back(std::move(q));
    }
    I.recompute_stats();
    if (!ensure(init_cells, err)) {
        release();
        return false;
    }
    return true;
}

uint8_t* KvElastic::pool(int i) const {
    if (!p_ || i < 0 || static_cast<size_t>(i) >= p_->pools.size()) return nullptr;
    return p_->pools[static_cast<size_t>(i)]->range.base();
}

int64_t KvElastic::cells_mapped() const { return p_->cached_cells; }
uint64_t KvElastic::mapped_bytes() const { return p_->cached_mapped_bytes; }
uint64_t KvElastic::full_bytes_total() const { return p_->cached_full_bytes; }

uint64_t KvElastic::active_bytes(int64_t active_cells) const {
    if (!p_ || active_cells <= 0) return 0;
    const Impl& I = *p_;
    uint64_t total = 0;
    for (const auto& q : I.pools) {
        const uint64_t mapped_b = static_cast<uint64_t>(q->mapped) * I.gran;
        total += kv_elastic_active_bytes(active_cells, q->per_cell, mapped_b, q->full);
    }
    return total;
}

uint64_t KvElastic::tail_bytes(int64_t active_cells) const {
    const uint64_t mapped = mapped_bytes();
    const uint64_t active = active_bytes(active_cells);
    return mapped > active ? (mapped - active) : 0;
}

bool KvElastic::ensure(int64_t cells, std::string& err) {
#if defined(__HIP_PLATFORM_AMD__)
    kv_elastic_gfx1101_hook_once(cells);
#endif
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
            h.clear();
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
    std::vector<int64_t> prev_mapped;
    prev_mapped.reserve(I.pools.size());
    for (const auto& q : I.pools) prev_mapped.push_back(q->mapped);
    auto return_chunk = [&](unsigned long long ch, size_t idx) {
        if (src_ && idx >= static_cast<size_t>(from_driver)) {
            src_->give(ch);
        } else {
            core::vmm_chunk_free(ch);
        }
    };
    size_t k = 0;
    for (size_t pi = 0; pi < I.pools.size(); ++pi) {
        auto& q = I.pools[pi];
        const int64_t need = q->chunks_for(cells, I.gran);
        if (need <= q->mapped) continue;
        if (!q->range.map_range(q->mapped, need, [&] { return k < h.size() ? h[k++] : 0ull; })) {
            std::vector<unsigned long long> reclaimed;
            // Roll back current pool and all earlier pools mapped in this ensure() call.
            for (size_t r = 0; r <= pi; ++r) {
                auto& rq = I.pools[r];
                const int64_t end_i = (r == pi) ? need : rq->mapped;
                for (int64_t i = prev_mapped[r]; i < end_i; ++i) {
                    if (const unsigned long long uh = rq->range.unmap(i)) {
                        reclaimed.push_back(uh);
                    }
                }
                rq->mapped = prev_mapped[r];
            }
            (void)reclaimed;
            for (size_t j = 0; j < h.size(); ++j) {
                return_chunk(h[j], j);
            }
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
    if (!p_) return;
#if defined(STRATA_USE_HIP)
    // HIP, #7884: when a context ends the grown KV chunks used to go back to the expert range (src_->give: hipMemMap of the chunk under the experts again).  On the ROCm 7.13 runtime of the hip-rx6000 and hip-rx9070 packages
    // (also 7.10 and 7.12 on gfx103x) the first device operation after that remap faults (illegal memory access, the next request dies).  The chunks now STAY mapped as KV: nothing is handed back and nothing is
    // remapped under the experts, the next growth reuses them, and the experts the KV took stay in pinned RAM (bounded by the largest context used, not by the number of requests).
    // STRATA_Q4_ELASTIC_KEEP=0 or opt-in STRATA_KV_ELASTIC_TRIM=1 restores the hand-back dynamically (safe on ROCm 10.2 / gfx1101).
    if (src_ && env_default_on("STRATA_Q4_ELASTIC_KEEP") && !kv_elastic_trim_enabled()) return;
#endif
    p_->reclaim_above(0, src_);
}

uint64_t KvElastic::trim_to_fit(int64_t active_cells, bool force) {
    if (!p_ || p_->pools.empty()) return 0;
    if (!force && !kv_elastic_trim_enabled()) return 0;
    return p_->reclaim_above(active_cells > 0 ? active_cells : 0, src_);
}

uint64_t KvElastic::zero_active_range(int64_t active_cells, cudaStream_t stream) {
    if (!p_ || active_cells <= 0) return 0;
    Impl& I = *p_;
    uint64_t zeroed = 0;
    for (const auto& q : I.pools) {
        const uint64_t mapped_b = static_cast<uint64_t>(q->mapped) * I.gran;
        const uint64_t bytes = kv_elastic_active_bytes(active_cells, q->per_cell, mapped_b, q->full);
        if (bytes == 0 || !q->range.base()) continue;
        if (cudaMemsetAsync(q->range.base(), 0, static_cast<size_t>(bytes), stream) == cudaSuccess) {
            zeroed += bytes;
        }
    }
    return zeroed;
}

bool KvElastic::copy_active_from(const KvElastic& src, int64_t active_cells, cudaStream_t stream, std::string& err) {
    if (active_cells <= 0) return true;
    if (!p_ || !src.p_) { err = "kv_elastic copy_active_from: uninitialized state"; return false; }
    if (this == &src) return true;
    Impl& dst_I = *p_;
    const Impl& src_I = *src.p_;
    if (dst_I.pools.size() != src_I.pools.size()) {
        err = "kv_elastic copy_active_from: pool count mismatch";
        return false;
    }
    const int64_t copy_cells = std::min<int64_t>(active_cells, src.cells_mapped());
    if (copy_cells <= 0) return true;
    if (!ensure(copy_cells, err)) return false;
    for (size_t i = 0; i < dst_I.pools.size(); ++i) {
        const auto& sq = src_I.pools[i];
        const auto& dq = dst_I.pools[i];
        if (sq->per_cell != dq->per_cell) {
            err = "kv_elastic copy_active_from: pool per_cell stride mismatch";
            return false;
        }
        const uint64_t src_mapped_b = static_cast<uint64_t>(sq->mapped) * src_I.gran;
        const uint64_t dst_mapped_b = static_cast<uint64_t>(dq->mapped) * dst_I.gran;
        const uint64_t bytes = kv_elastic_active_bytes(
            copy_cells,
            dq->per_cell,
            std::min<uint64_t>(src_mapped_b, dst_mapped_b),
            std::min<uint64_t>(sq->full, dq->full));
        if (bytes == 0 || !sq->range.base() || !dq->range.base()) continue;
        const cudaError_t ce = cudaMemcpyAsync(
            dq->range.base(), sq->range.base(), static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) {
            err = std::string("kv_elastic copy_active_from: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

uint64_t kv_elastic_trim_to_fit(KvElastic& kv, int64_t active_cells, bool force) {
    return kv.trim_to_fit(active_cells, force);
}

std::string KvElastic::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "kv: %.2f of %.2f GiB mapped under %d pools (virtual, grows with the context)", mapped_bytes() / 1073741824.0, full_bytes_total() / 1073741824.0, static_cast<int>(p_->pools.size()));
    return b;
}

}  // namespace strata::q4lite
