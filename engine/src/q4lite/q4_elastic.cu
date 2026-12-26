// src/q4lite/q4_elastic.cu - see q4_elastic.hpp.
#include "q4_elastic.hpp"

#include "strata/core/vmm.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>

#include "q4_env.hpp"
#include <cstring>
#include <cmath>
#include <filesystem>
#include <map>
#include <numeric>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/gfx1101_hybrid_attn_traits.cuh"
#endif

namespace strata::q4lite {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "q4_elastic.cu requires RDNA3 Wave32");
#endif

#if defined(__HIP_PLATFORM_AMD__)
static inline void elastic_hybrid_attn_traits_hook_once(int n_tokens) noexcept {
    namespace ha = strata::kernels::hip::hybrid_attn;
    static std::atomic<bool> s_logged{false};
    if (s_logged.exchange(true, std::memory_order_relaxed)) return;
    const auto cfg = ha::hybrid_attn_gate_from_env();
    const bool enabled = ha::hybrid_attn_traits_enabled();
    if (env_is_one("STRATA_SWIFT_TELEMETRY")) {
        std::fprintf(stderr,
                     "[q4_elastic] hybrid_attn_traits=%d gate_enabled=%d tokens=%d SCR=0B\n",
                     enabled ? 1 : 0, cfg.enabled ? 1 : 0, n_tokens);
    }
    (void)cfg;
    (void)enabled;
    (void)n_tokens;
}
#endif

__global__ void __launch_bounds__(128, 4) count_route_kernel(const int* __restrict__ ridx, int n_pairs, size_t base, int n_exp, float* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    // MALL-preserving cached load (avoid slc=1 nontemporal bypass on RDNA3 gfx1101).
    const int e = ridx[i];
    if (e >= 0 && e < n_exp) atomicAdd(cnt + base + static_cast<size_t>(e), 1.0f);
}

void elastic_count_route(const int* ridx, int n_pairs, int il, int n_exp, float* d_cnt, cudaStream_t s) {
    if (!ridx || !d_cnt || n_pairs <= 0 || n_exp <= 0 || il < 0) return;
    // Wave32-granular block sizing avoids idle waves during decode (n_pairs <= 32 -> 1 Wave32).
    const int blk = n_pairs <= 32 ? 32 : (n_pairs <= 64 ? 64 : 128);
    count_route_kernel<<<(n_pairs + blk - 1) / blk, blk, 0, s>>>(ridx, n_pairs, static_cast<size_t>(il) * static_cast<size_t>(n_exp), n_exp, d_cnt);
}

namespace {
std::string cu_msg(cudaError_t e, const char* what) { return std::string(what) + ": " + cudaGetErrorString(e); }
constexpr size_t kStage = 64ull << 20;
constexpr int kRescueSlots = 48;

inline cudaError_t elastic_sync_stream(cudaStream_t st) {
    const cudaError_t q = cudaStreamQuery(st);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaStreamSynchronize(st);
}

inline cudaError_t elastic_sync_event(cudaEvent_t ev) {
    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaEventSynchronize(ev);
}

int64_t elastic_parse_pos_i64_env(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return 0;
    errno = 0;
    char* endp = nullptr;
    const long long v = std::strtoll(s, &endp, 10);
    if (errno == ERANGE || endp == s || *endp != '\0' || v <= 0) return 0;
    constexpr long long kMaxMib = (INT64_MAX >> 20);
    return static_cast<int64_t>(v > kMaxMib ? kMaxMib : v);
}

uint64_t elastic_safe_cap_mib() {
    static std::atomic<int64_t> cache{-1};
    const int64_t cached = cache.load(std::memory_order_relaxed);
    if (cached >= 0) return static_cast<uint64_t>(cached);
    int64_t v = 0;
#if !defined(__HIP_PLATFORM_AMD__)
    v = elastic_parse_pos_i64_env("STRATA_CUDA_SAFE_CAP_MIB");
#endif
    if (v <= 0) v = elastic_parse_pos_i64_env("STRATA_HIP_SAFE_CAP_MIB");
    if (v <= 0) v = elastic_parse_pos_i64_env("STRATA_SAFE_HIP_CAP_MIB");
    const int64_t val = v > 0 ? v : 0;
    cache.store(val, std::memory_order_relaxed);
    return static_cast<uint64_t>(val);
}

bool elastic_env_flag_cached(std::atomic<int>& slot, const char* name) {
    const int c = slot.load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    const bool v = env_is_one(name);
    slot.store(v ? 2 : 1, std::memory_order_relaxed);
    return v;
}

bool elastic_rescue_ring_enabled() {
    static std::atomic<int> cache{0};
    return elastic_env_flag_cached(cache, "STRATA_Q4_RESCUE_RING");
}

bool elastic_immutable_mirror_enabled() {
    static std::atomic<int> cache{0};
    return elastic_env_flag_cached(cache, "STRATA_Q4_IMMUTABLE_MIRROR");
}

bool elastic_strict_zero_ssd() {
    static std::atomic<int> cache{0};
    return elastic_env_flag_cached(cache, "STRATA_STRICT_ZERO_SSD");
}

uint64_t elastic_avail_vram(size_t freeb, size_t totalb, uint64_t floor_bytes, uint64_t vram_cap_bytes,
                            uint64_t expert_total, uint64_t rescue_reserve, uint64_t* cap_mib_out = nullptr) {
    uint64_t avail = freeb > floor_bytes ? static_cast<uint64_t>(freeb) - floor_bytes : 0ull;
    if (vram_cap_bytes) avail = std::min<uint64_t>(avail, vram_cap_bytes);
    const uint64_t cap_mib = elastic_safe_cap_mib();
    if (cap_mib > 0) {
        const uint64_t cap_bytes = cap_mib << 20;
        const uint64_t used = totalb > freeb ? static_cast<uint64_t>(totalb - freeb) : 0ull;
        const uint64_t safe_rem = cap_bytes > used ? cap_bytes - used : 0ull;
        if (cap_mib_out && safe_rem < avail) *cap_mib_out = cap_mib;
        avail = std::min<uint64_t>(avail, safe_rem);
    }
    if (rescue_reserve && avail < expert_total) avail = avail > rescue_reserve ? avail - rescue_reserve : 0ull;
    return avail;
}
}  // namespace

namespace {
constexpr float kDecayShort = 0.97857206f;      // 2^(-1/32) per token
constexpr float kDecayLong = 0.99996534f;       // 2^(-1/20000) per token
constexpr uint32_t kUsageMagic = 0x53553451u;   // "Q4US"

// the profile: magic, version 1, n, total expert bytes, tokens behind it, then n floats (the long-term decayed picks)
bool usage_load(const std::string& path, size_t n, uint64_t total, std::vector<float>& lt, float& tokens) {
    if (path.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[3];
    uint64_t tb = 0;
    float tk = 0;
    bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == kUsageMagic && hdr[1] == 1 && hdr[2] == n && std::fread(&tb, 8, 1, f) == 1 && tb == total && std::fread(&tk, 4, 1, f) == 1 && std::isfinite(tk) && tk >= 0.0f;
    if (ok) {
        lt.resize(n);
        ok = std::fread(lt.data(), 4, n, f) == n;
        if (ok) {
            for (float& v : lt) {
                if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
            }
        }
    }
    std::fclose(f);
    if (ok) tokens = tk;
    return ok;
}

bool usage_save(const std::string& path, const std::vector<float>& lt, uint64_t total, float tokens) {
    if (path.empty()) return false;
    const size_t slash = path.find_last_of("/\\");
    if (slash != std::string::npos) {
        std::error_code ec;
        std::filesystem::create_directories(path.substr(0, slash), ec);
    }
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {kUsageMagic, 1u, static_cast<uint32_t>(lt.size())};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(&total, 8, 1, f) == 1 && std::fwrite(&tokens, 4, 1, f) == 1 && std::fwrite(lt.data(), 4, lt.size(), f) == lt.size();
    ok = (std::fflush(f) == 0) && ok;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) { std::remove(tmp.c_str()); return false; }
#ifdef _WIN32
    std::remove(path.c_str());
#endif
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
    return true;
}
}  // namespace

struct ElasticExperts::Impl {
    GpuModel* m = nullptr;
    core::VmmRange range;
    uint8_t* arena = nullptr;                  // pinned copy of the pool bytes [arena_lo, arena_hi): behind the card prefix (and the bytes of experts that left the card)
    uint64_t arena_lo = 0, arena_hi = 0;
    uint8_t* ap(uint64_t o) const { return arena + (o - arena_lo); }
    const uint8_t** d_tab = nullptr;           // device table [layer * n_exp + expert] -> slab address (model.d_slab_ptrs)
    const uint8_t** h_tab = nullptr;           // its pinned host mirror
    // ---- the SSD tier: experts beyond the RAM budget stay in the file; a pinned ring holds the ones the current layers selected
    std::vector<uint8_t> is_ssd;
    int n_ssd = 0, n_exp = 0;
    std::vector<uint64_t> file_off;            // per key: offset in Section 4 of the file
    uint64_t file_base = 0;
    platform::DirectFile df;
    uint32_t align = 4096;
    uint8_t* ring = nullptr;
    size_t stride = 0;
    int slots = 0, hand = 0;
    std::vector<int32_t> slot_owner, slot_of;
    std::vector<uint64_t> slot_stamp;
    std::vector<uint32_t> ssd_seen_gen;
    uint32_t ssd_seen_epoch = 0u;
    std::vector<uint32_t> ssd_miss, ssd_changed;
    uint64_t tick = 0;
    int* ridx_host = nullptr;
    size_t ridx_cap = 0;
    uint64_t st_reads = 0, st_bytes = 0, st_hits = 0, st_calls = 0;
    double st_wait_s = 0;
    bool rescue_on = false;
    uint8_t* rescue_ring = nullptr;
    size_t rescue_stride = 0;
    int rescue_slots = 0, rescue_hand = 0;
    std::vector<int32_t> rescue_owner, rescue_of;
    std::vector<uint64_t> rescue_stamp;
    std::vector<uint8_t> rescue_layer_dirty;
    std::vector<uint32_t> rescue_seen_gen;
    uint32_t rescue_seen_epoch = 0u;
    std::vector<uint32_t> rescue_miss;
    uint64_t rescue_tick = 0, rescue_calls = 0, rescue_hits = 0, rescue_copies = 0, rescue_bytes = 0;
    std::vector<uint64_t> off, end;            // per expert key: byte offset in the pool, offset + slab bytes
    std::vector<uint64_t> starts;              // the slab offsets, ascending (pool order)
    // the start of the slab that contains byte pos (pos itself when it is a slab boundary): a chunk boundary can cut a slab, and the part below it moves with it
    uint64_t slab_floor(uint64_t pos) const {
        auto it = std::upper_bound(starts.begin(), starts.end(), pos);
        return it == starts.begin() ? pos : *(it - 1);
    }
    uint64_t total = 0;
    int64_t n_exp_total = 0;
    bool quiet = false;
    // ---- the runtime usage tracking
    std::vector<float> score;                  // decayed picks (half-life 32 tokens): what the swaps decide on
    std::vector<float> longterm;               // decayed picks (half-life about 20000 tokens): the per-user profile
    std::vector<float> h_delta;                // the picks since the last tick (fallback if pinned alloc fails)
    float* h_delta_pinned = nullptr;           // pinned host mirror for stream-async usage D2H
    float lt_tokens = 0.0f;                    // tokens behind `longterm` (decayed the same way)
    uint8_t* swap_stage[2] = {nullptr, nullptr};  // pinned, double-buffered slabs for async swaps
    cudaEvent_t swap_ev[2] = {nullptr, nullptr};
    bool swap_ev_armed[2] = {false, false};
    int swap_buf = 0;
    int swaps_per_round = 0;
    int prev_n = 0, calls_since = 0;
    double tokens_pending = 0, tokens_seen = 0;
    uint64_t rounds = 0, swaps = 0, picks = 0, picks_card = 0, picks_card_first = 0, picks_first = 0, picks_last = 0, picks_card_last = 0;
    uint64_t kv_reserve = 0;
    std::string usage_path;
    bool track_on = false;
    cudaStream_t xfer_stream = nullptr;        // non-blocking HIP DMA stream (avoids legacy default-stream PCIe stalls)
    std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> tick_cls;   // hoisted per-tick swap candidates (size -> (card, host))
    // v0.2.37 Opt-in zero-stall 4-stage async hot-expert promotion (STRATA_Q4_ASYNC_ELASTIC=1, default OFF)
    enum class AsyncState : uint8_t { Idle = 0, UsageInFlight = 1, DemoteCopy = 2, PromoteCopy = 3, FinalizeA = 4 };
    struct AsyncSwapPair { uint32_t A, B; size_t sz; uint64_t offA, offB; };
    static constexpr int kMaxAsyncSwaps = 8;
    AsyncState async_st = AsyncState::Idle;
    bool async_inited = false;
    bool async_failed = false;
    double async_tokens_pending = 0.0;
    cudaStream_t promo_stream = nullptr;
    cudaEvent_t ev_usage_ready = nullptr, ev_promo_done = nullptr, ev_s_rerouted = nullptr;
    uint8_t* async_stage = nullptr;
    size_t async_stage_stride = 0;
    const uint8_t** h_null_pinned = nullptr;
    std::vector<AsyncSwapPair> active_swaps;

    static bool async_elastic_on() noexcept {
        static std::atomic<int> slot{-1};
        return elastic_env_flag_cached(slot, "STRATA_Q4_ASYNC_ELASTIC");
    }

    uint64_t prefix_bytes(int64_t mapped, uint64_t G) const { return std::min<uint64_t>(total, static_cast<uint64_t>(mapped) * G); }

    // writes the table from the current prefix and uploads it asynchronously on stream `s` (or xfer_stream + sync when s == nullptr)
    bool publish(uint64_t prefix, std::string& err, cudaStream_t s = nullptr) {
        if (n_exp_total <= 0) return true;
        const uint8_t* vbase = range.base();
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const size_t z = static_cast<size_t>(k);
            if (end[z] <= prefix) {
                if (rescue_on && rescue_of[z] >= 0) {
                    rescue_owner[static_cast<size_t>(rescue_of[z])] = -1;
                    rescue_of[z] = -1;
                }
                h_tab[z] = vbase + off[z];
            } else if (!is_ssd.empty() && is_ssd[z]) {
                h_tab[z] = slot_of[z] >= 0 ? ring + static_cast<size_t>(slot_of[z]) * stride : nullptr;
            } else if (rescue_on && rescue_of[z] >= 0) {
                h_tab[z] = rescue_ring + static_cast<size_t>(rescue_of[z]) * rescue_stride;
            } else {
                h_tab[z] = ap(off[z]);
            }
        }
        const cudaStream_t st = s ? s : xfer_stream;
        cudaError_t e = cudaMemcpyAsync(d_tab, h_tab, static_cast<size_t>(n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice, st);
        if (e == cudaSuccess && s == nullptr) e = elastic_sync_stream(st);
        if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "slab table upload"); return false; }
        if (rescue_on) std::fill(rescue_layer_dirty.begin(), rescue_layer_dirty.end(), 0);
        int nv = 0;
        uint64_t bv = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const bool in = end[static_cast<size_t>(k)] <= prefix;
            m->expert_in_vram[static_cast<size_t>(k)] = in ? 1 : 0;
            if (in) { ++nv; bv += m->experts[static_cast<size_t>(k)].body_bytes; }
        }
        m->experts_vram = nv;
        m->experts_host = static_cast<int>(n_exp_total) - nv;
        m->expert_vram_bytes = bv;
        m->expert_host_bytes = total - bv;
        return true;
    }
    int64_t resident_count(uint64_t prefix) const {
        int64_t n = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) n += end[static_cast<size_t>(k)] <= prefix ? 1 : 0;
        return n;
    }
};

ElasticExperts::ElasticExperts() : p_(new Impl) {}
ElasticExperts::~ElasticExperts() { release(); delete p_; }

void ElasticExperts::release() {
    if (!p_) return;
    if (p_->track_on && p_->rounds && !p_->quiet) {
        std::printf("usage tracking: %llu rounds, %llu swaps, %.1f %% of the routed experts were on the card (first round %.1f %%, now %.1f %%)\n", static_cast<unsigned long long>(p_->rounds), static_cast<unsigned long long>(p_->swaps),
                    p_->picks ? 100.0 * static_cast<double>(p_->picks_card) / static_cast<double>(p_->picks) : 0.0, p_->picks_first ? 100.0 * static_cast<double>(p_->picks_card_first) / static_cast<double>(p_->picks_first) : 0.0, p_->picks_last ? 100.0 * static_cast<double>(p_->picks_card_last) / static_cast<double>(p_->picks_last) : 0.0);
    }
    if (!elastic_strict_zero_ssd() && p_->track_on && p_->tokens_seen >= 256 && !p_->usage_path.empty()) usage_save(p_->usage_path, p_->longterm, p_->total, p_->lt_tokens);
    if (!p_->n_ssd && p_->arena_hi && !p_->quiet) std::printf("drive reads of experts: 0 (every expert was in VRAM or pinned RAM)\n");
    if (p_->n_ssd && p_->st_calls && !p_->quiet) std::printf("%s\n", report().c_str());   // what the SSD tier did over the run
    const bool has_gpu_state = (p_->m != nullptr || p_->arena != nullptr || p_->ring != nullptr || p_->rescue_ring != nullptr ||
                                p_->d_tab != nullptr || p_->xfer_stream != nullptr || p_->promo_stream != nullptr ||
                                p_->async_stage != nullptr || mapped_ != 0);
    if (has_gpu_state) cudaDeviceSynchronize();
    p_->range.release();
    if (p_->arena) { cudaFreeHost(p_->arena); p_->arena = nullptr; }
    p_->arena_lo = p_->arena_hi = 0;
    if (p_->ring) { cudaFreeHost(p_->ring); p_->ring = nullptr; }
    if (p_->promo_stream) { cudaStreamDestroy(p_->promo_stream); p_->promo_stream = nullptr; }
    if (p_->ev_usage_ready) { cudaEventDestroy(p_->ev_usage_ready); p_->ev_usage_ready = nullptr; }
    if (p_->ev_promo_done) { cudaEventDestroy(p_->ev_promo_done); p_->ev_promo_done = nullptr; }
    if (p_->ev_s_rerouted) { cudaEventDestroy(p_->ev_s_rerouted); p_->ev_s_rerouted = nullptr; }
    if (p_->async_stage) { cudaFreeHost(p_->async_stage); p_->async_stage = nullptr; }
    if (p_->h_null_pinned) { cudaFreeHost(const_cast<uint8_t**>(p_->h_null_pinned)); p_->h_null_pinned = nullptr; }
    p_->active_swaps.clear(); p_->async_st = Impl::AsyncState::Idle; p_->async_inited = false; p_->async_failed = false;
    if (p_->rescue_ring) { cudaFree(p_->rescue_ring); p_->rescue_ring = nullptr; }
    p_->rescue_on = false; p_->rescue_slots = p_->rescue_hand = 0; p_->rescue_stride = 0;
    p_->rescue_tick = p_->rescue_calls = p_->rescue_hits = p_->rescue_copies = p_->rescue_bytes = 0;
    p_->rescue_owner.clear(); p_->rescue_of.clear(); p_->rescue_stamp.clear();
    p_->rescue_layer_dirty.clear(); p_->rescue_seen_gen.clear(); p_->rescue_seen_epoch = 0u; p_->rescue_miss.clear();
    p_->ssd_seen_gen.clear(); p_->ssd_seen_epoch = 0u; p_->ssd_miss.clear(); p_->ssd_changed.clear();
    p_->is_ssd.clear(); p_->file_off.clear(); p_->slot_owner.clear(); p_->slot_of.clear(); p_->slot_stamp.clear();
    p_->off.clear(); p_->end.clear(); p_->starts.clear(); p_->score.clear(); p_->longterm.clear();
    p_->h_delta.clear(); p_->tick_cls.clear();
    p_->n_ssd = 0; p_->n_exp_total = 0; p_->track_on = false;
    if (p_->h_tab) { cudaFreeHost(const_cast<uint8_t**>(p_->h_tab)); p_->h_tab = nullptr; }
    if (p_->ridx_host) { cudaFreeHost(p_->ridx_host); p_->ridx_host = nullptr; p_->ridx_cap = 0; }
    p_->df.close();
    if (p_->m) { p_->m->stager = nullptr; p_->m->tracker = nullptr; }
    for (int b = 0; b < 2; ++b) {
        if (p_->swap_ev_armed[b]) { (void) elastic_sync_event(p_->swap_ev[b]); p_->swap_ev_armed[b] = false; }
        if (p_->swap_ev[b]) { cudaEventDestroy(p_->swap_ev[b]); p_->swap_ev[b] = nullptr; }
    }
    if (p_->swap_stage[0]) { cudaFreeHost(p_->swap_stage[0]); p_->swap_stage[0] = nullptr; p_->swap_stage[1] = nullptr; }
    p_->swap_buf = 0;
    if (p_->h_delta_pinned) { cudaFreeHost(p_->h_delta_pinned); p_->h_delta_pinned = nullptr; }
    if (p_->m && p_->m->d_usage) { cudaFree(p_->m->d_usage); p_->m->d_usage = nullptr; }
    if (p_->d_tab) { cudaFree(p_->d_tab); p_->d_tab = nullptr; }
    if (p_->xfer_stream) { cudaStreamDestroy(p_->xfer_stream); p_->xfer_stream = nullptr; }
    if (p_->m) { p_->m->d_slab_ptrs = nullptr; p_->m->d_sec4 = nullptr; p_->m = nullptr; }
    mapped_ = total_chunks_ = 0;
}

bool ElasticExperts::init(const Q4File& f, GpuModel& model, const ElasticOptions& opt, std::string& err) {
    release();
    Impl& I = *p_;
    I.m = &model;
    I.quiet = opt.quiet;
    if (!core::vmm_available()) { err = "elastic experts need the driver's virtual memory API (cuMemCreate / cuMemMap): not available on this card or driver"; return false; }
    gran_ = core::vmm_granularity();
    if (gran_ == 0) { err = "elastic experts: invalid zero VMM granularity"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const Q4Cfg& cfg = model.cfg;
    I.total = f.section_bytes(4);
    const uint64_t base = f.section_offset(4);
    std::string d_err;
    if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }

    // ---- descriptors and slab spans (the same fields GpuModel::load fills in Mode A)
    if (cfg.n_layers <= 0 || cfg.n_exp <= 0) { err = "elastic experts: invalid layer or expert count"; return false; }
    const size_t n = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_exp);
    I.n_exp_total = static_cast<int64_t>(n);
    model.experts.assign(n, ExpertDesc{});
    model.expert_in_vram.assign(n, 0);
    I.off.assign(n, 0);
    I.end.assign(n, 0);
    I.n_exp = cfg.n_exp;
    I.file_base = base;
    if (cudaMallocHost(reinterpret_cast<void**>(const_cast<uint8_t***>(&I.h_tab)), n * sizeof(void*)) != cudaSuccess) { (void) cudaGetLastError(); err = "pinned slab table"; return false; }
    for (size_t z = 0; z < n; ++z) I.h_tab[z] = nullptr;
    I.slot_of.assign(n, -1);
    I.is_ssd.assign(n, 0);
    std::vector<uint64_t>& file_off = I.file_off;
    file_off.assign(n, 0);
    uint64_t max_body = 0;
    for (int il = 0; il < cfg.n_layers; ++il)
        for (int eid = 0; eid < cfg.n_exp; ++eid) {
            const auto& en = f.expert(il, eid);
            ExpertDesc d;
            d.off = en.body_offset;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(en.dn_offset);
            d.body_bytes = static_cast<int>(en.body_bytes);
            const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
            model.experts[k] = d;
            file_off[k] = en.body_offset;
            max_body = std::max<uint64_t>(max_body, static_cast<uint64_t>(d.body_bytes));
            model.min_code = std::min({model.min_code, d.gu_code, d.dn_code});
            model.has_code[d.gu_code & 15] = model.has_code[d.dn_code & 15] = true;
        }
    const uint64_t slab_align = (max_body + 4095ull) & ~4095ull;
    const bool rescue_req = elastic_rescue_ring_enabled();
    const uint64_t rescue_reserve = rescue_req ? static_cast<uint64_t>(kRescueSlots) * slab_align : 0ull;
    // ---- the pool layout: the slabs packed in HOT ORDER (opt.order, hottest first; id order when empty), the same offsets in the card range and in the pinned
    // arena, so the experts on the card are always a prefix of the pool and a chunk taken from its tail moves the coldest ones
    {
        std::vector<uint32_t> order = opt.order;
        if (order.size() != n) { order.resize(n); std::iota(order.begin(), order.end(), 0u); }
        // a per-user profile from an earlier run: the experts that run really used go first (the placement starts warm); the others keep the file's STRP order
        std::vector<float> lt;
        float lt_tokens = 0;
        if (opt.swaps_per_round > 0 && usage_load(opt.usage_path, n, I.total, lt, lt_tokens) && lt_tokens >= 256.0f) {
            std::vector<uint32_t> rankpos(n);
            for (size_t i = 0; i < n; ++i) rankpos[order[i]] = static_cast<uint32_t>(i);
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const float va = lt[a] >= 2.0f ? lt[a] : 0.0f, vb = lt[b] >= 2.0f ? lt[b] : 0.0f;
                if (va != vb) return va > vb;
                return rankpos[a] < rankpos[b];
            });
            I.longterm = lt;
            I.lt_tokens = lt_tokens;
            if (!opt.quiet) std::printf("q4lite tier: the placement starts from the usage profile %s (%.0f tokens)\n", opt.usage_path.c_str(), lt_tokens);
        }
        // a floor of card residents per slab size class: the swaps pair slabs of the same size, so a class with nothing on the card (Balanced: the 1.39 MB class, the coldest by hit per byte) could never swap.
        // The prefix that will be on the card is estimated from the free memory; the hottest members of a class that is short of the floor take the place of the coldest entries at the end of the prefix.
        {
            size_t fr = 0, tb = 0;
            cudaMemGetInfo(&fr, &tb);
            const uint64_t av = elastic_avail_vram(fr, tb, opt.floor_bytes, opt.vram_cap_bytes, I.total, rescue_reserve);
            const uint64_t chunks = std::min<uint64_t>((I.total + gran_ - 1) / gran_, av / gran_);
            const uint64_t pest = std::min<uint64_t>(I.total, chunks * gran_);
            const size_t floor_n = static_cast<size_t>(std::max(1, cfg.n_layers));   // one per layer
            std::map<uint32_t, size_t> in_prefix, in_all;
            size_t cut = 0;
            uint64_t acc = 0;
            for (size_t i = 0; i < order.size(); ++i) {
                const uint32_t sz = static_cast<uint32_t>(model.experts[order[i]].body_bytes);
                ++in_all[sz];
                if (cut == i && acc + sz <= pest) { acc += sz; cut = i + 1; ++in_prefix[sz]; }
            }
            if (cut > 0 && cut < order.size()) {
                std::vector<uint32_t> prefix(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(cut)), rest(order.begin() + static_cast<std::ptrdiff_t>(cut), order.end());
                std::vector<uint32_t> out;
                bool changed = false;
                for (const auto& c : in_all) {
                    const uint32_t sz = c.first;
                    const size_t want = std::min(floor_n, c.second);
                    size_t have = in_prefix[sz];
                    while (have < want) {
                        auto it = std::find_if(rest.begin(), rest.end(), [&](uint32_t k) { return static_cast<uint32_t>(model.experts[k].body_bytes) == sz; });
                        if (it == rest.end()) break;
                        const uint32_t k = *it;
                        rest.erase(it);
                        uint64_t freed = 0;
                        out.clear();
                        while (freed < sz) {   // the coldest entries of other classes that stay above their own floor make room
                            int found = -1;
                            for (size_t j = prefix.size(); j-- > 0;) {
                                const uint32_t sj = static_cast<uint32_t>(model.experts[prefix[j]].body_bytes);
                                if (sj != sz && in_prefix[sj] > std::min(floor_n, in_all[sj])) { found = static_cast<int>(j); break; }
                            }
                            if (found < 0) break;
                            const uint32_t sj = static_cast<uint32_t>(model.experts[prefix[static_cast<size_t>(found)]].body_bytes);
                            freed += sj;
                            --in_prefix[sj];
                            out.push_back(prefix[static_cast<size_t>(found)]);
                            prefix.erase(prefix.begin() + found);
                        }
                        if (freed < sz) { rest.insert(rest.begin(), k); rest.insert(rest.begin(), out.rbegin(), out.rend()); changed = true; break; }
                        prefix.push_back(k);
                        ++in_prefix[sz];
                        ++have;
                        rest.insert(rest.begin(), out.rbegin(), out.rend());
                        changed = true;
                    }
                }
                if (changed) {
                    order = prefix;
                    order.insert(order.end(), rest.begin(), rest.end());
                    if (!opt.quiet) std::printf("q4lite tier: the placement keeps at least %zu experts of every slab size on the card so the swaps can pair them\n", floor_n);
                }
            }
        }
        uint64_t at = 0;
        I.starts.clear();
        I.starts.reserve(n);
        for (uint32_t k : order) {
            I.starts.push_back(at);
            I.off[k] = at;
            at += model.experts[k].body_bytes;
            I.end[k] = at;
        }
        if (at != I.total) { err = "expert bytes do not add up to Section 4"; return false; }
    }
    if (cudaStreamCreateWithFlags(&I.xfer_stream, cudaStreamNonBlocking) != cudaSuccess) { (void) cudaGetLastError(); I.xfer_stream = nullptr; }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&model.d_experts), n * sizeof(ExpertDesc));
    if (e == cudaSuccess) e = cudaMemcpyAsync(model.d_experts, model.experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice, I.xfer_stream);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&I.d_tab), n * sizeof(void*));
    if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert tables"); return false; }
    model.expert_bytes = I.total;

    // ---- the range and the card prefix
    total_chunks_ = static_cast<int64_t>((I.total + gran_ - 1) / gran_);
    if (!I.range.reserve(static_cast<uint64_t>(total_chunks_) * gran_)) { err = "could not reserve the expert address range"; return false; }

    size_t freeb = 0, totalb = 0;
    e = cudaMemGetInfo(&freeb, &totalb);
    if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "cudaMemGetInfo"); return false; }
    uint64_t safe_cap_applied = 0;
    const uint64_t avail = elastic_avail_vram(freeb, totalb, opt.floor_bytes, opt.vram_cap_bytes, I.total, rescue_reserve, &safe_cap_applied);
    if (safe_cap_applied && !opt.quiet) {
        const uint64_t used = totalb > freeb ? static_cast<uint64_t>(totalb - freeb) : 0ull;
        std::printf("q4lite tier: STRATA_HIP_SAFE_CAP_MIB=%llu MiB caps expert VRAM to %llu MiB (used %llu MiB)\n",
                    static_cast<unsigned long long>(safe_cap_applied), static_cast<unsigned long long>(avail >> 20), static_cast<unsigned long long>(used >> 20));
    }
    const int64_t avail_chunks = static_cast<int64_t>(avail / gran_);
    const int64_t want = (total_chunks_ < avail_chunks) ? total_chunks_ : avail_chunks;
    if (want > 0) I.range.map_range(0, want, [] { return 0ull; });
    mapped_ = 0;
    while (mapped_ < total_chunks_ && I.range.mapped(mapped_)) ++mapped_;
    const uint64_t P = I.prefix_bytes(mapped_, gran_);

    // ---- which experts live where: the card prefix [0, P), pinned RAM [P, R) within the budget, the drive beyond R (the coldest ones).  Pinning fails soft (the owner's rule: RAM before the drive, but never
    // a crash): when the driver cannot pin the RAM tier (or the ring) the budget shrinks and the coldest experts of the RAM tier go to the drive instead.
    uint64_t budget = opt.ram_budget_bytes;
    uint64_t R = I.total;
    const bool imm_mirror_env = elastic_immutable_mirror_enabled();
    const bool defer_all_vram_arena = (mapped_ >= total_chunks_ && !imm_mirror_env &&
                                       opt.test_pin_limit_bytes == 0 && opt.kv_reserve_bytes == 0 && opt.usage_path.empty());
    for (int attempt = 0;; ++attempt) {
        R = I.total;
        I.arena_lo = 0;
        I.n_ssd = 0;
        std::fill(I.is_ssd.begin(), I.is_ssd.end(), 0);
        if (defer_all_vram_arena) {
            I.arena_lo = 0;
            I.arena_hi = 0;
            break;
        }
        if (budget) {
            const bool imm_mirror = imm_mirror_env && budget >= I.total;
            uint64_t lo_raw = imm_mirror ? 0 : (P > opt.kv_reserve_bytes ? P - opt.kv_reserve_bytes : 0);   // full RAM mirror eliminates swap D2H
            I.arena_lo = I.slab_floor(lo_raw);
            const uint64_t home = P - I.arena_lo;
            const uint64_t room = budget > home ? budget - home : 0;
            uint64_t want_R = std::min<uint64_t>(I.total, P + room);
            if (want_R < I.total) {   // some experts stay on the drive: the pinned ring (default 1024 slots, measured: 256 slots read 2.4 GiB and decoded 40.5 tok/s, 2048 read 0.9 GiB and decoded 48.1) comes out of the same budget
                const uint64_t ring_bytes = static_cast<uint64_t>(std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024)) * slab_align;
                want_R = std::min<uint64_t>(I.total, P + (room > ring_bytes ? room - ring_bytes : 0));
            }
            if (want_R < I.total) {   // the last whole slab that ends within the budget
                if (elastic_strict_zero_ssd()) {
                    err = "q4lite tier: STRATA_STRICT_ZERO_SSD=1 forbids SSD expert spillover (increase --ram-budget-mib or free RAM)";
                    return false;
                }
                R = P;
                for (size_t z = 0; z < n; ++z) if (I.end[z] <= want_R && I.end[z] > R) R = I.end[z];
                for (size_t z = 0; z < n; ++z) if (I.end[z] > R && I.end[z] > P) { I.is_ssd[z] = 1; ++I.n_ssd; }
            }
        }
        I.arena_hi = R;
        // the pinned copy behind the prefix (the drive's experts are left in the file), and the ring of the SSD tier
        bool ok = true;
        const char* what = "";
        const uint64_t arena_bytes = R > I.arena_lo ? (R - I.arena_lo) : 0ull;
        if (arena_bytes > 0) {
            e = (opt.test_pin_limit_bytes && arena_bytes > opt.test_pin_limit_bytes)
                ? cudaErrorMemoryAllocation
                : cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(arena_bytes));
            if (e != cudaSuccess) { I.arena = nullptr; (void) cudaGetLastError(); ok = false; what = "the RAM tier"; }
        }
        if (ok && I.n_ssd) {
            I.align = 4096;
            I.stride = static_cast<size_t>(slab_align);
            I.slots = std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024);   // a layer selects at most n_exp distinct experts; more slots keep the experts of earlier tokens
            if ((opt.test_pin_limit_bytes && I.stride * static_cast<size_t>(I.slots) > opt.test_pin_limit_bytes) || cudaMallocHost(reinterpret_cast<void**>(&I.ring), I.stride * static_cast<size_t>(I.slots)) != cudaSuccess) { I.ring = nullptr; (void) cudaGetLastError(); ok = false; what = "the ring of the SSD tier"; }
        }
        if (ok) break;
        if (I.arena) { cudaFreeHost(I.arena); I.arena = nullptr; }
        if (mapped_ >= total_chunks_ && !I.n_ssd) break;   // everything fits on the card: the host copy is made when the first KV chunk asks (take)
        const uint64_t held = R - I.arena_lo + static_cast<uint64_t>(I.n_ssd ? I.stride * static_cast<size_t>(I.slots) : 0);
        if (attempt >= 14 || held < (256ull << 20)) {
            err = std::string("the driver could not pin RAM for ") + what + " (" + std::to_string(held >> 20) + " MiB); lower --ram-budget-mib or raise --ram-reserve-mib";
            return false;
        }
        budget = held - std::max<uint64_t>(held / 6, 512ull << 20);   // 15 % smaller, at least 512 MiB: the coldest experts of the RAM tier go to the drive
        std::fprintf(stderr, "q4lite tier: pinning %llu MiB of RAM failed for %s: the RAM tier shrinks to %llu MiB and the coldest experts stay on the drive\n", static_cast<unsigned long long>(held >> 20), what, static_cast<unsigned long long>(budget >> 20));
    }
    if (mapped_ >= total_chunks_ && !I.arena) err.clear();
    I.kv_reserve = opt.kv_reserve_bytes;
    if (!opt.quiet) {   // the slab size classes: the swaps pair slabs of the same size, so a class with nothing on the card cannot swap
        std::map<uint32_t, std::pair<int, int>> cls;
        for (size_t z = 0; z < n; ++z) { auto& c = cls[static_cast<uint32_t>(model.experts[z].body_bytes)]; ++c.first; if (I.end[z] <= P) ++c.second; }
        std::printf("q4lite tier: slab size classes (bytes: on the card / all):");
        for (const auto& c : cls) std::printf(" %u: %d / %d;", c.first, c.second.second, c.second.first);
        std::printf("\n");
    }
    if (I.n_ssd) {
        if (!I.df.open(opt.path, err)) { err = "the SSD tier cannot open " + opt.path + ": " + err; return false; }
        I.align = std::max<uint32_t>(4096, I.df.sector_alignment());
        if (I.stride % I.align != 0) { err = "the ring stride is not a multiple of the drive's sector size"; return false; }
        if (reinterpret_cast<uintptr_t>(I.ring) % I.align != 0) { err = "the pinned ring is not sector aligned"; return false; }
        I.slot_owner.assign(static_cast<size_t>(I.slots), -1);
        I.slot_stamp.assign(static_cast<size_t>(I.slots), 0);
        I.ssd_seen_gen.assign(static_cast<size_t>(cfg.n_exp), 0u);
        I.ssd_seen_epoch = 0u;
        I.ssd_miss.reserve(static_cast<size_t>(cfg.n_exp));
        I.ssd_changed.reserve(static_cast<size_t>(cfg.n_exp) * 2);
    }
    uint64_t non_ssd_bytes = 0;
    for (size_t z = 0; z < n; ++z) {
        if (!I.is_ssd[z]) non_ssd_bytes += static_cast<uint64_t>(model.experts[z].body_bytes);
    }
    if (non_ssd_bytes > 0) {   // Section 4 is read in file order, double-buffered in up to 32 MiB windows so NVMe reads overlap PCIe H2D DMA.
        const size_t half_stage = static_cast<size_t>(std::min<uint64_t>(kStage / 2, std::max<uint64_t>(max_body, non_ssd_bytes)));
        void* stage = nullptr;
        e = cudaMallocHost(&stage, half_stage * 2);
        if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "stage buffer"); return false; }
        uint8_t* stages[2] = { static_cast<uint8_t*>(stage), static_cast<uint8_t*>(stage) + half_stage };
        cudaEvent_t ev[2] = { nullptr, nullptr };
        bool ev_armed[2] = { false, false };
        int buf = 0;
#if defined(__linux__)
        int advise_fd = !f.path().empty() ? ::open(f.path().c_str(), O_RDONLY) : -1;
#endif
        auto cleanup_stage = [&]() {
            for (int b = 0; b < 2; ++b) {
                if (ev_armed[b]) { (void) elastic_sync_event(ev[b]); ev_armed[b] = false; }
                if (ev[b]) { cudaEventDestroy(ev[b]); ev[b] = nullptr; }
            }
#if defined(__linux__)
            if (advise_fd >= 0) { ::close(advise_fd); advise_fd = -1; }
#endif
            cudaFreeHost(stage);
        };
        if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
            err = cu_msg(cudaGetLastError(), "stage events");
            cleanup_stage();
            return false;
        }
        std::vector<uint32_t> by_file(n);
        std::iota(by_file.begin(), by_file.end(), 0u);
        std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });
        auto next_window = [&](size_t start_i, size_t& out_i, size_t& out_j, uint64_t& out_w0, uint64_t& out_w1) -> bool {
            size_t ii = start_i;
            while (ii < n && I.is_ssd[by_file[ii]]) ++ii;
            if (ii >= n) return false;
            const uint64_t w0 = file_off[by_file[ii]];
            size_t jj = ii;
            uint64_t w1 = w0;
            while (jj < n && !I.is_ssd[by_file[jj]] && file_off[by_file[jj]] == w1 && w1 + model.experts[by_file[jj]].body_bytes - w0 <= half_stage) {
                w1 += model.experts[by_file[jj]].body_bytes;
                ++jj;
            }
            out_i = ii; out_j = jj; out_w0 = w0; out_w1 = w1;
            return true;
        };
        size_t i = 0, j = 0;
        uint64_t w0 = 0, w1 = 0;
        bool has_win = next_window(0, i, j, w0, w1);
#if defined(__linux__)
        if (has_win && advise_fd >= 0 && j > i) {
            ::posix_fadvise(advise_fd, static_cast<off_t>(base + w0), static_cast<off_t>(w1 - w0), POSIX_FADV_WILLNEED);
        }
#endif
        while (has_win) {
            if (j == i) { err = "slab larger than the staging window"; cleanup_stage(); return false; }
            size_t ni = 0, nj = 0;
            uint64_t nw0 = 0, nw1 = 0;
            const bool has_next = next_window(j, ni, nj, nw0, nw1);
            if (ev_armed[buf]) {
                e = elastic_sync_event(ev[buf]);
                ev_armed[buf] = false;
                if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert upload sync"); cleanup_stage(); return false; }
            }
            uint8_t* st = stages[buf];
            if (!f.reader().read_at(base + w0, st, static_cast<size_t>(w1 - w0), err)) { cleanup_stage(); return false; }
#if defined(__linux__)
            if (has_next && advise_fd >= 0 && nj > ni) {
                ::posix_fadvise(advise_fd, static_cast<off_t>(base + nw0), static_cast<off_t>(nw1 - nw0), POSIX_FADV_WILLNEED);
            }
#endif
            // Issue coalesced async PCIe H2D copies for contiguous VRAM slabs first, then overlap RAM-tier memcpy while DMA runs.
            bool any_h2d = false;
            size_t a = i;
            while (a < j) {
                const uint32_t k0 = by_file[a];
                if (I.end[k0] > P) { ++a; continue; }
                const uint64_t f_start = file_off[k0];
                const uint64_t d_start = I.off[k0];
                size_t run_bytes = static_cast<size_t>(model.experts[k0].body_bytes);
                size_t b_idx = a + 1;
                while (b_idx < j) {
                    const uint32_t kn = by_file[b_idx];
                    if (I.end[kn] <= P && file_off[kn] == f_start + run_bytes && I.off[kn] == d_start + run_bytes) {
                        run_bytes += static_cast<size_t>(model.experts[kn].body_bytes);
                        ++b_idx;
                    } else {
                        break;
                    }
                }
                e = cudaMemcpyAsync(I.range.base() + d_start, st + (f_start - w0), run_bytes, cudaMemcpyHostToDevice, I.xfer_stream);
                if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert upload"); cleanup_stage(); return false; }
                any_h2d = true;
                a = b_idx;
            }
            for (size_t r = i; r < j; ++r) {
                const uint32_t k = by_file[r];
                if (I.end[k] > P) {
                    const uint8_t* src = st + (file_off[k] - w0);
                    const size_t nb = static_cast<size_t>(model.experts[k].body_bytes);
                    std::memcpy(I.ap(I.off[k]), src, nb);
                }
            }
            if (any_h2d) {
                e = cudaEventRecord(ev[buf], I.xfer_stream);
                if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert upload event"); cleanup_stage(); return false; }
                ev_armed[buf] = true;
                buf ^= 1;
            }
            has_win = has_next;
            i = ni; j = nj; w0 = nw0; w1 = nw1;
        }
        for (int b = 0; b < 2; ++b) {
            if (ev_armed[b]) {
                e = elastic_sync_event(ev[b]);
                ev_armed[b] = false;
                if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert upload sync"); cleanup_stage(); return false; }
            }
        }
        cleanup_stage();
    }
    if (!I.publish(P, err)) return false;
    model.d_slab_ptrs = I.d_tab;
    model.d_sec4 = I.range.base();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opt.quiet && I.n_ssd)
        std::printf("q4lite tier: %d experts (%.1f %%) stay in the model file (RAM budget %llu MiB): read through a pinned ring of %d slots when a layer selects them\n", I.n_ssd, 100.0 * I.n_ssd / static_cast<double>(n), static_cast<unsigned long long>(opt.ram_budget_bytes >> 20), I.slots);
    if (I.n_ssd) model.stager = this;
    if (rescue_req && I.n_ssd == 0 && I.arena && mapped_ < total_chunks_ && slab_align > 0) {
        const size_t rbytes = static_cast<size_t>(kRescueSlots) * static_cast<size_t>(slab_align);
        if (cudaMalloc(reinterpret_cast<void**>(&I.rescue_ring), rbytes) == cudaSuccess) {
            I.rescue_on = true; I.rescue_slots = kRescueSlots; I.rescue_stride = static_cast<size_t>(slab_align);
            I.rescue_hand = 0; I.rescue_tick = 0;
            I.rescue_owner.assign(static_cast<size_t>(kRescueSlots), -1);
            I.rescue_of.assign(n, -1);
            I.rescue_stamp.assign(static_cast<size_t>(kRescueSlots), 0);
            I.rescue_layer_dirty.assign(static_cast<size_t>(cfg.n_layers), 0);
            I.rescue_seen_gen.assign(static_cast<size_t>(cfg.n_exp), 0u);
            I.rescue_seen_epoch = 0u;
            I.rescue_miss.clear(); I.rescue_miss.reserve(static_cast<size_t>(cfg.n_exp));
            I.rescue_calls = I.rescue_hits = I.rescue_copies = I.rescue_bytes = 0;
            model.stager = this;
            if (!opt.quiet)
                std::printf("q4lite tier: SmallTide GPU rescue ring enabled (%d slots, %.1f MiB VRAM, 0-SSD pinned RAM H2D)\n",
                            I.rescue_slots, rbytes / 1048576.0);
        } else {
            I.rescue_ring = nullptr;
            (void) cudaGetLastError();
        }
    }
    if (opt.swaps_per_round > 0 && I.arena) {   // the usage tracking: only where there is a RAM tier to swap with (the host copy exists)
        I.swaps_per_round = opt.swaps_per_round;
        I.usage_path = opt.usage_path;
        I.score.assign(n, 0.0f);
        if (I.longterm.size() != n) { I.longterm.assign(n, 0.0f); I.lt_tokens = 0.0f; }
        bool ok = cudaMalloc(reinterpret_cast<void**>(&model.d_usage), n * sizeof(float)) == cudaSuccess &&
                  cudaMemsetAsync(model.d_usage, 0, n * sizeof(float), I.xfer_stream) == cudaSuccess &&
                  elastic_sync_stream(I.xfer_stream) == cudaSuccess;
        if (ok) {
            if (cudaMallocHost(reinterpret_cast<void**>(&I.swap_stage[0]), slab_align * 2) == cudaSuccess) {
                I.swap_stage[1] = I.swap_stage[0] + slab_align;
                if (cudaEventCreateWithFlags(&I.swap_ev[0], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&I.swap_ev[1], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    for (int b = 0; b < 2; ++b) if (I.swap_ev[b]) { cudaEventDestroy(I.swap_ev[b]); I.swap_ev[b] = nullptr; }
                    I.swap_stage[1] = nullptr;
                }
            } else {
                (void) cudaGetLastError();
                ok = cudaMallocHost(reinterpret_cast<void**>(&I.swap_stage[0]), slab_align) == cudaSuccess;
                I.swap_stage[1] = nullptr;
            }
        }
        if (ok) {
            I.swap_ev_armed[0] = I.swap_ev_armed[1] = false;
            I.swap_buf = 0;
            if (cudaMallocHost(reinterpret_cast<void**>(&I.h_delta_pinned), n * sizeof(float)) != cudaSuccess) {
                I.h_delta_pinned = nullptr;
                I.h_delta.assign(n, 0.0f);
                (void) cudaGetLastError();
            }
            I.track_on = true;
            model.tracker = this;
        }
        else {
            if (model.d_usage) { cudaFree(model.d_usage); model.d_usage = nullptr; }
            for (int b = 0; b < 2; ++b) if (I.swap_ev[b]) { cudaEventDestroy(I.swap_ev[b]); I.swap_ev[b] = nullptr; }
            if (I.swap_stage[0]) { cudaFreeHost(I.swap_stage[0]); I.swap_stage[0] = nullptr; I.swap_stage[1] = nullptr; }
            (void) cudaGetLastError();
            std::fprintf(stderr, "q4lite tier: the usage tracking could not allocate its buffers: off\n");
        }
    }
    else if (!opt.quiet) std::printf("q4lite tier: every expert is in VRAM or pinned RAM, nothing is read from the drive (RAM budget %llu MiB)\n", static_cast<unsigned long long>(opt.ram_budget_bytes >> 20));
    if (!opt.quiet)
        std::printf("q4lite tier: %lld of %lld MiB of experts on the card (%.1f %% of the experts), the rest in pinned RAM; floor %llu MiB, %.1f s\n", static_cast<long long>(P >> 20),
                    static_cast<long long>(I.total >> 20), 100.0 * resident_fraction(), static_cast<unsigned long long>(opt.floor_bytes >> 20), s);
    return true;
}

double ElasticExperts::resident_fraction() const {
    if (!p_ || p_->n_exp_total == 0) return 0.0;
    return static_cast<double>(p_->resident_count(p_->prefix_bytes(mapped_, gran_))) / static_cast<double>(p_->n_exp_total);
}

// the coldest chunks of the card prefix leave: their experts are copied to the pinned arena first, the table points there, then the chunks are unmapped
bool ElasticExperts::take(int64_t n, std::vector<unsigned long long>& out) {
    if (!p_) return false;
    Impl& I = *p_;
    if (n <= 0) return true;
    if (n > mapped_) return false;
    {
        const cudaError_t se = cudaDeviceSynchronize();             // nothing may read the chunks that go
        if (se != cudaSuccess) { (void) cudaGetLastError(); std::fprintf(stderr, "q4lite elastic: the card reports %s before the KV takes its chunks\n", cudaGetErrorString(se)); return false; }
    }
    if (I.async_st != Impl::AsyncState::Idle) {
        if (I.async_st == Impl::AsyncState::PromoteCopy) {
            for (const auto& sw : I.active_swaps) {
                I.h_tab[sw.B] = I.range.base() + sw.offA;
                I.m->expert_in_vram[sw.B] = 1;
                const cudaError_t ce = cudaMemcpy(I.d_tab + sw.B, I.h_tab + sw.B, sizeof(void*), cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "q4lite elastic: d_tab update failed (%s) before KV take\n", cudaGetErrorString(ce));
                    return false;
                }
            }
            I.async_st = Impl::AsyncState::FinalizeA;
        }
        if (I.async_st == Impl::AsyncState::FinalizeA) {
            for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                const auto& sw = I.active_swaps[i];
                std::memcpy(I.ap(sw.offB), I.async_stage + i * I.async_stage_stride, sw.sz);
                std::swap(I.off[sw.A], I.off[sw.B]);
                std::swap(I.end[sw.A], I.end[sw.B]);
                I.h_tab[sw.A] = I.ap(I.off[sw.A]);
                const cudaError_t ce = cudaMemcpy(I.d_tab + sw.A, I.h_tab + sw.A, sizeof(void*), cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "q4lite elastic: d_tab update failed (%s) before KV take\n", cudaGetErrorString(ce));
                    return false;
                }
            }
            I.swaps += static_cast<uint64_t>(I.active_swaps.size());
        }
        I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_tokens_pending = 0.0;
    }
    const int64_t new_mapped = mapped_ - n;
    uint64_t lo = I.prefix_bytes(new_mapped, gran_);
    const uint64_t hi = I.prefix_bytes(mapped_, gran_);
    if (!I.arena) {                      // everything was on the card: the host copy is made now, of the whole prefix (one device-to-host pass)
        if (cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total)) != cudaSuccess) { I.arena = nullptr; (void) cudaGetLastError(); return false; }
        I.arena_lo = 0;
        I.arena_hi = I.total;
        lo = 0;
    }
    lo = I.slab_floor(lo);               // a slab cut by the chunk boundary goes whole
    if (lo < I.arena_lo) return false;   // the pinned home of the card prefix (--ram-budget-mib) is used up
    // a slab cut by the TOP of the card prefix is on the host already (its card part was never written): only whole slabs below it are copied
    const uint64_t hi_copy = hi >= I.total ? I.total : I.slab_floor(hi);
    if (hi_copy > lo) {
        cudaError_t e = cudaMemcpyAsync(I.ap(lo), I.range.base() + lo, static_cast<size_t>(hi_copy - lo), cudaMemcpyDeviceToHost, I.xfer_stream);
        if (e != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    lo = I.prefix_bytes(new_mapped, gran_);
    std::string err;
    if (!I.publish(lo, err)) return false;
    for (int64_t i = mapped_ - 1; i >= new_mapped; --i) {
        const unsigned long long h = I.range.unmap(i);
        if (h) out.push_back(h);
    }
    mapped_ = new_mapped;
    evicted_ += static_cast<uint64_t>(n);
    return true;
}

// chunks come back (the context ended): the hottest experts of the host copy return to the card
void ElasticExperts::give(const std::vector<unsigned long long>& chunks) {
    if (!p_ || chunks.empty()) return;
    Impl& I = *p_;
    if (mapped_ < total_chunks_ && I.arena) cudaDeviceSynchronize();
    if (I.async_st != Impl::AsyncState::Idle) {
        if (I.async_st == Impl::AsyncState::PromoteCopy) {
            for (const auto& sw : I.active_swaps) {
                I.h_tab[sw.B] = I.range.base() + sw.offA;
                I.m->expert_in_vram[sw.B] = 1;
                const cudaError_t ce = cudaMemcpy(I.d_tab + sw.B, I.h_tab + sw.B, sizeof(void*), cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "q4lite elastic: d_tab update failed (%s) in KV give\n", cudaGetErrorString(ce));
                    return;
                }
            }
            I.async_st = Impl::AsyncState::FinalizeA;
        }
        if (I.async_st == Impl::AsyncState::FinalizeA) {
            for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                const auto& sw = I.active_swaps[i];
                std::memcpy(I.ap(sw.offB), I.async_stage + i * I.async_stage_stride, sw.sz);
                std::swap(I.off[sw.A], I.off[sw.B]);
                std::swap(I.end[sw.A], I.end[sw.B]);
                I.h_tab[sw.A] = I.ap(I.off[sw.A]);
                const cudaError_t ce = cudaMemcpy(I.d_tab + sw.A, I.h_tab + sw.A, sizeof(void*), cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "q4lite elastic: d_tab update failed (%s) in KV give\n", cudaGetErrorString(ce));
                    return;
                }
            }
            I.swaps += static_cast<uint64_t>(I.active_swaps.size());
        }
        I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_tokens_pending = 0.0;
    }
    size_t used = 0;
    while (used < chunks.size() && mapped_ < total_chunks_ && I.arena) {
        const unsigned long long h = chunks[used];
        if (!I.range.map_range(mapped_, mapped_ + 1, [h] { return h; })) break;
        const uint64_t chunk_lo = static_cast<uint64_t>(mapped_) * gran_, hi = std::min<uint64_t>(I.total, chunk_lo + gran_);
        const uint64_t lo = I.slab_floor(chunk_lo);   // the part of a slab cut by the boundary that lies in the chunk below was never written to the card
        const uint64_t hi_c = std::min<uint64_t>(hi, I.arena_hi);   // the part beyond the RAM budget (the drive's experts) is not promoted
        if (lo < I.arena_lo || hi_c <= lo) { I.range.unmap(mapped_); break; }
        if (cudaMemcpyAsync(I.range.base() + lo, I.ap(lo), static_cast<size_t>(hi_c - lo), cudaMemcpyHostToDevice, I.xfer_stream) != cudaSuccess) {
            (void) cudaGetLastError();
            I.range.unmap(mapped_);
            break;
        }
        ++mapped_;
        ++used;
        ++promoted_;
    }
    for (size_t i = used; i < chunks.size(); ++i) core::vmm_chunk_free(chunks[i]);
    if (used > 0) {
        std::string err;
        I.publish(I.prefix_bytes(mapped_, gran_), err);
    }
}


// ExpertTracker: every few dozen forward() calls the stream is synchronised, the routed-expert counts are read and cleared, the decayed scores updated, and hot experts of the RAM tier are swapped
// with cold experts of the card prefix (same slab size, so the slots stay as they are).  The expert on the card goes to the RAM tier's slot first (device to host), then the hot one is copied in.
bool ElasticExperts::tick(int n_tokens, cudaStream_t s, std::string& err) {
#if defined(__HIP_PLATFORM_AMD__)
    elastic_hybrid_attn_traits_hook_once(n_tokens);
#endif
    if (!p_ || !p_->track_on) return true;
    Impl& I = *p_;
    I.tokens_pending += I.prev_n;
    I.prev_n = n_tokens;
    ++I.calls_since;
    // v0.2.37 Zero-stall 4-stage async promotion state machine (STRATA_Q4_ASYNC_ELASTIC=1):
    // Eliminates blocking stream sync on compute stream `s`.
    if (Impl::async_elastic_on() && !I.async_failed) {
        const size_t n = static_cast<size_t>(I.n_exp_total);
        if (!I.m || !I.m->d_usage || n == 0) return true;
        if (!I.async_inited) {
            I.async_inited = true;
            uint64_t max_b = 0;
            for (size_t z = 0; z < n; ++z)
                max_b = std::max<uint64_t>(max_b, static_cast<uint64_t>(I.m->experts[z].body_bytes));
            const size_t st_stride = static_cast<size_t>((max_b + 4095ull) & ~4095ull);
            bool aok = st_stride > 0 &&
                       I.h_delta_pinned != nullptr &&
                       !I.rescue_on &&
                       cudaStreamCreateWithFlags(&I.promo_stream, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaEventCreateWithFlags(&I.ev_usage_ready, cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventCreateWithFlags(&I.ev_promo_done, cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventCreateWithFlags(&I.ev_s_rerouted, cudaEventDisableTiming) == cudaSuccess &&
                       cudaMallocHost(reinterpret_cast<void**>(&I.async_stage),
                                      static_cast<size_t>(Impl::kMaxAsyncSwaps) * st_stride) == cudaSuccess &&
                       cudaMallocHost(reinterpret_cast<void**>(const_cast<uint8_t***>(&I.h_null_pinned)),
                                      sizeof(void*)) == cudaSuccess;
            if (aok) {
                I.async_stage_stride = st_stride;
                *I.h_null_pinned = nullptr;
            } else {
                (void) cudaGetLastError();
                if (I.promo_stream) { cudaStreamDestroy(I.promo_stream); I.promo_stream = nullptr; }
                if (I.ev_usage_ready) { cudaEventDestroy(I.ev_usage_ready); I.ev_usage_ready = nullptr; }
                if (I.ev_promo_done) { cudaEventDestroy(I.ev_promo_done); I.ev_promo_done = nullptr; }
                if (I.ev_s_rerouted) { cudaEventDestroy(I.ev_s_rerouted); I.ev_s_rerouted = nullptr; }
                if (I.async_stage) { cudaFreeHost(I.async_stage); I.async_stage = nullptr; }
                if (I.h_null_pinned) { cudaFreeHost(const_cast<uint8_t**>(I.h_null_pinned)); I.h_null_pinned = nullptr; }
                I.async_failed = true;
            }
        }
        if (!I.async_failed) {
            const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
            auto poll_ev = [&](cudaEvent_t ev, const char* what, bool& ready) -> bool {
                const cudaError_t q = cudaEventQuery(ev);
                if (q == cudaErrorNotReady) { ready = false; return true; }
                if (q != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(q, what); I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_failed = true; return false; }
                ready = true; return true;
            };
            if (I.async_st == Impl::AsyncState::UsageInFlight) {
                bool ready = false;
                if (!poll_ev(I.ev_promo_done, "async usage event", ready) || !ready) return err.empty();
                const float tk = static_cast<float>(I.async_tokens_pending);
                const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
                double picks = 0, on_card = 0;
                for (size_t k = 0; k < n; ++k) {
                    const float d = (std::isfinite(I.h_delta_pinned[k]) && I.h_delta_pinned[k] > 0.0f)
                                        ? I.h_delta_pinned[k] : 0.0f;
                    const float ns = I.score[k] * ds + d;
                    const float nl = I.longterm[k] * dl + d;
                    I.score[k] = std::isfinite(ns) ? ns : 0.0f;
                    I.longterm[k] = std::isfinite(nl) ? nl : 0.0f;
                    picks += d;
                    if (I.end[k] <= prefix) on_card += d;
                }
                I.lt_tokens = I.lt_tokens * dl + tk;
                I.tokens_seen += I.async_tokens_pending;
                I.picks += static_cast<uint64_t>(picks);
                I.picks_card += static_cast<uint64_t>(on_card);
                I.picks_last = static_cast<uint64_t>(picks);
                I.picks_card_last = static_cast<uint64_t>(on_card);
                if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
                ++I.rounds;
                I.async_tokens_pending = 0.0;

                if (I.swaps_per_round <= 0 || I.tokens_seen < 16) { I.async_st = Impl::AsyncState::Idle; return true; }
                const uint64_t cardlim = prefix > I.kv_reserve ? prefix - I.kv_reserve : 0;
                for (auto& kv : I.tick_cls) { kv.second.first.clear(); kv.second.second.clear(); }
                for (size_t k = 0; k < n; ++k) {
                    if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
                    const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
                    if (I.end[k] <= cardlim) I.tick_cls[sz].first.push_back(static_cast<uint32_t>(k));
                    else if (I.off[k] >= prefix && I.end[k] <= I.arena_hi) I.tick_cls[sz].second.push_back(static_cast<uint32_t>(k));
                }
                I.active_swaps.clear();
                const int max_batch = std::min(I.swaps_per_round, Impl::kMaxAsyncSwaps);
                for (auto& kv : I.tick_cls) {
                    auto& card = kv.second.first;
                    auto& host = kv.second.second;
                    const size_t need_k = std::min({card.size(), host.size(), static_cast<size_t>(max_batch - static_cast<int>(I.active_swaps.size()))});
                    if (need_k == 0) continue;
                    std::partial_sort(card.begin(), card.begin() + static_cast<std::ptrdiff_t>(need_k), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
                    std::partial_sort(host.begin(), host.begin() + static_cast<std::ptrdiff_t>(need_k), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
                    for (size_t i = 0; i < need_k && static_cast<int>(I.active_swaps.size()) < max_batch; ++i) {
                        const uint32_t A = card[i], B = host[i];
                        if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
                        const size_t sz = static_cast<size_t>(kv.first);
                        const size_t idx = I.active_swaps.size();
                        cudaError_t e = cudaMemcpyAsync(I.async_stage + idx * I.async_stage_stride,
                                                        I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost, I.promo_stream);
                        if (e != cudaSuccess) { err = cu_msg(e, "async elastic demote D2H"); I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_failed = true; return false; }
                        I.active_swaps.push_back(Impl::AsyncSwapPair{A, B, sz, I.off[A], I.off[B]});
                    }
                }
                if (I.active_swaps.empty()) { I.async_st = Impl::AsyncState::Idle; return true; }
                cudaEventRecord(I.ev_promo_done, I.promo_stream);
                I.async_st = Impl::AsyncState::DemoteCopy;
                return true;
            }
            if (I.async_st == Impl::AsyncState::DemoteCopy) {
                bool ready = false;
                if (!poll_ev(I.ev_promo_done, "async demote event", ready) || !ready) return err.empty();
                for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                    const auto& sw = I.active_swaps[i];
                    uint8_t* stage_ptr = I.async_stage + i * I.async_stage_stride;
                    I.h_tab[sw.A] = stage_ptr;
                    I.m->expert_in_vram[sw.A] = 0;
                    cudaError_t e = cudaMemcpyAsync(I.d_tab + sw.A, I.h_tab + sw.A, sizeof(void*), cudaMemcpyHostToDevice, s);
                    if (e != cudaSuccess) { err = cu_msg(e, "async elastic demote d_tab"); I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_failed = true; return false; }
                }
                cudaEventRecord(I.ev_s_rerouted, s);
                cudaStreamWaitEvent(I.promo_stream, I.ev_s_rerouted, 0);
                for (const auto& sw : I.active_swaps) {
                    cudaError_t e = cudaMemcpyAsync(I.range.base() + sw.offA, I.ap(sw.offB),
                                                    sw.sz, cudaMemcpyHostToDevice, I.promo_stream);
                    if (e != cudaSuccess) { err = cu_msg(e, "async elastic promote H2D"); I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_failed = true; return false; }
                }
                cudaEventRecord(I.ev_promo_done, I.promo_stream);
                I.async_st = Impl::AsyncState::PromoteCopy;
                return true;
            }
            if (I.async_st == Impl::AsyncState::PromoteCopy) {
                bool ready = false;
                if (!poll_ev(I.ev_promo_done, "async promote event", ready) || !ready) return err.empty();
                for (const auto& sw : I.active_swaps) {
                    I.h_tab[sw.B] = I.range.base() + sw.offA;
                    I.m->expert_in_vram[sw.B] = 1;
                    cudaError_t e = cudaMemcpyAsync(I.d_tab + sw.B, I.h_tab + sw.B, sizeof(void*), cudaMemcpyHostToDevice, s);
                    if (e != cudaSuccess) { err = cu_msg(e, "async elastic promote d_tab"); I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_failed = true; return false; }
                }
                cudaEventRecord(I.ev_s_rerouted, s);
                I.async_st = Impl::AsyncState::FinalizeA;
                return true;
            }
            if (I.async_st == Impl::AsyncState::FinalizeA) {
                bool ready = false;
                if (!poll_ev(I.ev_s_rerouted, "async finalize event", ready) || !ready) return err.empty();
                for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                    const auto& sw = I.active_swaps[i];
                    std::memcpy(I.ap(sw.offB), I.async_stage + i * I.async_stage_stride, sw.sz);
                    std::swap(I.off[sw.A], I.off[sw.B]);
                    std::swap(I.end[sw.A], I.end[sw.B]);
                    I.h_tab[sw.A] = I.ap(I.off[sw.A]);
                    cudaError_t e = cudaMemcpyAsync(I.d_tab + sw.A, I.h_tab + sw.A, sizeof(void*), cudaMemcpyHostToDevice, s);
                    if (e != cudaSuccess) { err = cu_msg(e, "async elastic finalize d_tab"); I.active_swaps.clear(); I.async_st = Impl::AsyncState::Idle; I.async_failed = true; return false; }
                }
                cudaEventRecord(I.ev_s_rerouted, s);
                cudaStreamWaitEvent(I.promo_stream, I.ev_s_rerouted, 0);
                I.swaps += static_cast<uint64_t>(I.active_swaps.size());
                I.active_swaps.clear();
                I.async_st = Impl::AsyncState::Idle;
                return true;
            }
            if (I.calls_since < 32 && I.tokens_pending < 256) return true;
            cudaEventRecord(I.ev_usage_ready, s);
            cudaStreamWaitEvent(I.promo_stream, I.ev_usage_ready, 0);
            cudaError_t e = cudaMemcpyAsync(I.h_delta_pinned, I.m->d_usage, n * sizeof(float), cudaMemcpyDeviceToHost, I.promo_stream);
            if (e == cudaSuccess) e = cudaMemsetAsync(I.m->d_usage, 0, n * sizeof(float), I.promo_stream);
            if (e != cudaSuccess) { err = cu_msg(e, "async usage tracking"); I.async_failed = true; return false; }
            cudaEventRecord(I.ev_promo_done, I.promo_stream);
            cudaStreamWaitEvent(s, I.ev_promo_done, 0);
            I.async_tokens_pending = I.tokens_pending;
            I.tokens_pending = 0;
            I.calls_since = 0;
            I.async_st = Impl::AsyncState::UsageInFlight;
            return true;
        }
    }
    if (I.calls_since < 32 && I.tokens_pending < 256) return true;
    const size_t n = static_cast<size_t>(I.n_exp_total);
    float* const delta_dst = I.h_delta_pinned ? I.h_delta_pinned : I.h_delta.data();
    if (!I.m || !I.m->d_usage || !delta_dst || n == 0) return true;
    cudaError_t e = cudaMemcpyAsync(delta_dst, I.m->d_usage, n * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaMemsetAsync(I.m->d_usage, 0, n * sizeof(float), s);
    if (e == cudaSuccess) e = elastic_sync_stream(s);
    if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "usage tracking"); return false; }
    const float tk = static_cast<float>(I.tokens_pending);
    const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
    const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
    double picks = 0, on_card = 0;
    for (size_t k = 0; k < n; ++k) {
        const float d = (std::isfinite(delta_dst[k]) && delta_dst[k] > 0.0f) ? delta_dst[k] : 0.0f;
        const float ns = I.score[k] * ds + d;
        const float nl = I.longterm[k] * dl + d;
        I.score[k] = std::isfinite(ns) ? ns : 0.0f;
        I.longterm[k] = std::isfinite(nl) ? nl : 0.0f;
        picks += d;
        if (I.end[k] <= prefix) on_card += d;
    }
    I.lt_tokens = I.lt_tokens * dl + tk;
    I.tokens_seen += I.tokens_pending;
    I.picks += static_cast<uint64_t>(picks);
    I.picks_card += static_cast<uint64_t>(on_card);
    I.picks_last = static_cast<uint64_t>(picks);
    I.picks_card_last = static_cast<uint64_t>(on_card);
    if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
    ++I.rounds;
    I.tokens_pending = 0;
    I.calls_since = 0;
    if (I.swaps_per_round <= 0 || I.tokens_seen < 16) return true;

    // candidates by slab size: card experts of the prefix (not the tail the KV may still take), RAM-tier experts of the pinned copy
    const uint64_t cardlim = prefix > I.kv_reserve ? prefix - I.kv_reserve : 0;
    for (auto& kv : I.tick_cls) { kv.second.first.clear(); kv.second.second.clear(); }
    for (size_t k = 0; k < n; ++k) {
        if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
        const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
        if (I.end[k] <= cardlim) I.tick_cls[sz].first.push_back(static_cast<uint32_t>(k));
        else if (I.off[k] >= prefix && I.end[k] <= I.arena_hi) I.tick_cls[sz].second.push_back(static_cast<uint32_t>(k));
    }
    int done = 0;
    for (auto& kv : I.tick_cls) {
        if (done >= I.swaps_per_round) break;
        auto& card = kv.second.first;
        auto& host = kv.second.second;
        const size_t need_k = std::min({card.size(), host.size(), static_cast<size_t>(I.swaps_per_round - done)});
        if (need_k == 0) continue;
        std::partial_sort(card.begin(), card.begin() + static_cast<std::ptrdiff_t>(need_k), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
        std::partial_sort(host.begin(), host.begin() + static_cast<std::ptrdiff_t>(need_k), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
        for (size_t i = 0; i < need_k && done < I.swaps_per_round; ++i) {
            const uint32_t A = card[i], B = host[i];
            if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
            const size_t sz = static_cast<size_t>(kv.first);
            uint8_t* stage_ptr = I.swap_stage[0];
            if (I.swap_stage[1] != nullptr) {
                const int b = I.swap_buf;
                if (I.swap_ev_armed[b]) {
                    e = elastic_sync_event(I.swap_ev[b]);
                    I.swap_ev_armed[b] = false;
                    if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert swap sync"); return false; }
                }
                stage_ptr = I.swap_stage[b];
            } else if (done > 0) {
                e = elastic_sync_stream(s);
                if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert swap sync"); return false; }
            }
            std::memcpy(stage_ptr, I.ap(I.off[B]), sz);                                                               // the hot expert's bytes out of the RAM tier
            e = cudaMemcpyAsync(I.ap(I.off[B]), I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost, s);            // the cold expert from the card into that slot
            if (e == cudaSuccess) e = cudaMemcpyAsync(I.range.base() + I.off[A], stage_ptr, sz, cudaMemcpyHostToDevice, s);   // the hot expert into the card slot
            if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert swap"); return false; }
            if (I.swap_stage[1] != nullptr) {
                const int b = I.swap_buf;
                e = cudaEventRecord(I.swap_ev[b], s);
                if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "expert swap event"); return false; }
                I.swap_ev_armed[b] = true;
                I.swap_buf ^= 1;
            }
            std::swap(I.off[A], I.off[B]);
            std::swap(I.end[A], I.end[B]);
            ++done;
        }
    }
    if (done) {
        if (!I.publish(prefix, err, s)) return false;
        I.swaps += static_cast<uint64_t>(done);
    }
    return true;
}

bool ElasticExperts::has_ssd() const { return p_ && p_->n_ssd > 0; }
bool ElasticExperts::has_rescue_ring() const { return p_ && p_->rescue_on; }

uint64_t ElasticExperts::pinned_bytes() const {
    if (!p_) return 0;
    return (p_->arena ? p_->arena_hi - p_->arena_lo : 0) + (p_->ring ? static_cast<uint64_t>(p_->stride) * static_cast<uint64_t>(p_->slots) : 0);
}

bool ElasticExperts::stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) {
    if (!p_) return true;
    Impl& I = *p_;
    if (I.n_ssd == 0 && !I.rescue_on) return true;
    if (n_pairs <= 0 || !d_ridx || il < 0 || !I.m || il >= I.m->cfg.n_layers || I.n_exp <= 0) return true;
    if (static_cast<size_t>(n_pairs) > I.ridx_cap) {
        if (I.ridx_host) { cudaFreeHost(I.ridx_host); I.ridx_host = nullptr; }
        const size_t next_cap = std::max<size_t>({static_cast<size_t>(n_pairs), I.ridx_cap * 2, 4096u});
        if (cudaMallocHost(reinterpret_cast<void**>(&I.ridx_host), next_cap * sizeof(int)) != cudaSuccess) { (void) cudaGetLastError(); I.ridx_host = nullptr; I.ridx_cap = 0; err = "pinned routing buffer"; return false; }
        I.ridx_cap = next_cap;
    }
    cudaError_t e = cudaMemcpyAsync(I.ridx_host, d_ridx, static_cast<size_t>(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = elastic_sync_stream(s);
    if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, I.rescue_on ? "rescue ring: routing read-back" : "SSD tier: routing read-back"); return false; }
    if (I.rescue_on) {
        const int E = I.n_exp;
        const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
        ++I.rescue_tick; ++I.rescue_calls;
        if (I.rescue_seen_gen.size() < static_cast<size_t>(E)) I.rescue_seen_gen.resize(static_cast<size_t>(E), 0u);
        if (++I.rescue_seen_epoch == 0u) {
            std::fill(I.rescue_seen_gen.begin(), I.rescue_seen_gen.end(), 0u);
            I.rescue_seen_epoch = 1u;
        }
        I.rescue_miss.clear();
        for (int i = 0; i < n_pairs; ++i) {
            const int ex = I.ridx_host[i];
            if (ex < 0 || ex >= E || I.rescue_seen_gen[static_cast<size_t>(ex)] == I.rescue_seen_epoch) continue;
            I.rescue_seen_gen[static_cast<size_t>(ex)] = I.rescue_seen_epoch;
            const size_t kz = static_cast<size_t>(il) * static_cast<size_t>(E) + static_cast<size_t>(ex);
            if (kz >= I.end.size()) continue;
            const uint32_t k = static_cast<uint32_t>(kz);
            if (I.end[kz] <= prefix || I.off[kz] < I.arena_lo || I.end[kz] > I.arena_hi) continue;
            const int sl = I.rescue_of[k];
            if (sl >= 0) { I.rescue_stamp[static_cast<size_t>(sl)] = I.rescue_tick; ++I.rescue_hits; }
            else I.rescue_miss.push_back(k);
        }
        for (uint32_t k : I.rescue_miss) {
            int slot = -1;
            for (int t = 0; t < I.rescue_slots; ++t) {
                int c = I.rescue_hand + t;
                if (c >= I.rescue_slots) c -= I.rescue_slots;
                if (I.rescue_stamp[static_cast<size_t>(c)] != I.rescue_tick) { slot = c; break; }
            }
            if (slot < 0) break;
            I.rescue_hand = (slot + 1 == I.rescue_slots) ? 0 : (slot + 1);
            const int32_t old = I.rescue_owner[static_cast<size_t>(slot)];
            if (old >= 0) {
                const size_t oz = static_cast<size_t>(old);
                I.rescue_of[oz] = -1;
                I.h_tab[oz] = I.end[oz] <= prefix ? (I.range.base() + I.off[oz]) : I.ap(I.off[oz]);
                I.rescue_layer_dirty[oz / static_cast<size_t>(E)] = 1;
            }
            I.rescue_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
            I.rescue_of[k] = slot;
            I.rescue_stamp[static_cast<size_t>(slot)] = I.rescue_tick;
            uint8_t* dst = I.rescue_ring + static_cast<size_t>(slot) * I.rescue_stride;
            const size_t nb = static_cast<size_t>(I.m->experts[k].body_bytes);
            e = cudaMemcpyAsync(dst, I.ap(I.off[k]), nb, cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "rescue ring: H2D slab copy"); return false; }
            I.h_tab[k] = dst;
            I.rescue_layer_dirty[static_cast<size_t>(il)] = 1;
            ++I.rescue_copies; I.rescue_bytes += nb;
        }
        if (I.rescue_layer_dirty[static_cast<size_t>(il)]) {
            const size_t base_k = static_cast<size_t>(il) * static_cast<size_t>(E);
            e = cudaMemcpyAsync(I.d_tab + base_k, I.h_tab + base_k, static_cast<size_t>(E) * sizeof(void*), cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "rescue ring: slab table slice upload"); return false; }
            I.rescue_layer_dirty[static_cast<size_t>(il)] = 0;
        }
        return true;
    }
    const int E = I.n_exp;
    ++I.tick;
    ++I.st_calls;
    if (I.ssd_seen_gen.size() < static_cast<size_t>(E)) I.ssd_seen_gen.resize(static_cast<size_t>(E), 0u);
    if (++I.ssd_seen_epoch == 0u) {
        std::fill(I.ssd_seen_gen.begin(), I.ssd_seen_gen.end(), 0u);
        I.ssd_seen_epoch = 1u;
    }
    I.ssd_miss.clear();
    for (int i = 0; i < n_pairs; ++i) {
        const int ex = I.ridx_host[i];
        if (ex < 0 || ex >= E || I.ssd_seen_gen[static_cast<size_t>(ex)] == I.ssd_seen_epoch) continue;
        I.ssd_seen_gen[static_cast<size_t>(ex)] = I.ssd_seen_epoch;
        const size_t kz = static_cast<size_t>(il) * static_cast<size_t>(E) + static_cast<size_t>(ex);
        if (kz >= I.is_ssd.size() || !I.is_ssd[kz]) continue;
        const uint32_t k = static_cast<uint32_t>(kz);
        if (I.slot_of[k] >= 0) { I.slot_stamp[static_cast<size_t>(I.slot_of[k])] = I.tick; ++I.st_hits; }
        else I.ssd_miss.push_back(k);
    }
    if (I.ssd_miss.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    I.ssd_changed.clear();
    for (uint32_t k : I.ssd_miss) {
        int slot = -1;
        for (int t = 0; t < I.slots; ++t) {
            int c = I.hand + t;
            if (c >= I.slots) c -= I.slots;
            if (I.slot_stamp[static_cast<size_t>(c)] != I.tick) { slot = c; break; }
        }
        if (slot < 0) { err = "SSD tier: more experts selected by one layer than ring slots"; return false; }
        I.hand = (slot + 1 == I.slots) ? 0 : (slot + 1);
        const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
        if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; I.ssd_changed.push_back(static_cast<uint32_t>(old)); }
        I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
        I.slot_of[k] = slot;
        I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
        uint8_t* dst = I.ring + static_cast<size_t>(slot) * I.stride;
        I.h_tab[k] = dst;
        I.ssd_changed.push_back(k);
        const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
        std::string serr;
        if (!I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(slot), serr)) { err = "SSD tier: " + serr; return false; }
        ++I.st_reads;
        I.st_bytes += len;
    }
    // every read of the layer in flight at once; wait for all of them
    size_t done = 0;
    platform::Completion comp[64];
    while (done < I.ssd_miss.size()) {
        const int r = I.df.wait(comp, 64, 20000);
        if (r <= 0) { err = "SSD tier: a read did not complete within 20 s"; return false; }
        for (int i = 0; i < r; ++i) {
            if (comp[i].tag == platform::DirectFile::WAKE_TAG) continue;
            const int slot = static_cast<int>(comp[i].tag);
            if (slot < 0 || slot >= I.slots) { err = "SSD tier: invalid completion slot index"; return false; }
            const int32_t owner = I.slot_owner[static_cast<size_t>(slot)];
            if (!comp[i].ok || owner < 0 || comp[i].bytes < static_cast<uint32_t>(I.m->experts[static_cast<size_t>(owner)].body_bytes)) { err = "SSD tier: a read of an expert failed or was short"; return false; }
            ++done;
        }
    }
    std::sort(I.ssd_changed.begin(), I.ssd_changed.end());
    I.ssd_changed.erase(std::unique(I.ssd_changed.begin(), I.ssd_changed.end()), I.ssd_changed.end());
    for (size_t idx = 0; idx < I.ssd_changed.size();) {
        const uint32_t k0 = I.ssd_changed[idx];
        size_t j = idx + 1;
        while (j < I.ssd_changed.size() && I.ssd_changed[j] == I.ssd_changed[j - 1] + 1) ++j;
        e = cudaMemcpyAsync(I.d_tab + k0, I.h_tab + k0, (j - idx) * sizeof(void*), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) { (void) cudaGetLastError(); err = cu_msg(e, "SSD tier: table update"); return false; }
        idx = j;
    }
    I.st_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

std::string ElasticExperts::report() const {
    char b[400];
    int n = std::snprintf(b, sizeof b, "tier: %lld of %lld chunks of experts on the card (%.1f %% of the experts), %llu chunks given to the KV, %llu taken back", static_cast<long long>(mapped_),
                          static_cast<long long>(total_chunks_), 100.0 * resident_fraction(), static_cast<unsigned long long>(evicted_), static_cast<unsigned long long>(promoted_));
    if (p_ && p_->n_ssd && n > 0 && n < static_cast<int>(sizeof b))
        std::snprintf(b + n, sizeof b - static_cast<size_t>(n), "; SSD tier: %llu layer calls, %llu ring hits, %llu reads (%.2f GiB), %.2f s waiting", static_cast<unsigned long long>(p_->st_calls),
                      static_cast<unsigned long long>(p_->st_hits), static_cast<unsigned long long>(p_->st_reads), p_->st_bytes / 1073741824.0, p_->st_wait_s);
    return b;
}

}  // namespace strata::q4lite
