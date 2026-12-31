// src/core/peer_experts.cpp - see include/strata/core/peer_experts.hpp.
#include "strata/core/peer_experts.hpp"
#include "strata/core/expert_transport_plan.hpp"
#include "strata/core/expert_helper_fill.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/peer_coverage.hpp"

#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/platform/cpu_relax.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__linux__)
#include <cctype>
#include <climits>
#include <unistd.h>
#endif

namespace strata::core {

static bool g_peer_portable = false;
void set_peer_portable(bool on) { g_peer_portable = on; }
bool peer_portable() { return g_peer_portable; }

namespace {

constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // entries per layer: a window's rows x top-10

struct Meta {                           // one block, uploaded with one copy per layer
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count[4];                   // [0] groups, [1] entries
    int32_t out_row[CAP];               // multi-GPU: compact row -> entry row in the host `out`
};

constexpr int kMaxTrackedPeerDevices = 32;
std::array<std::atomic<uint8_t>, kMaxTrackedPeerDevices> g_peer_direct_for_dev{};

bool parse_peer_env_int(const char* name, int& out) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE ||
        parsed < (std::numeric_limits<int>::min)() || parsed > (std::numeric_limits<int>::max)()) return false;
    out = (int) parsed;
    return true;
}

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    bool switched = false;
    explicit On(int dev) {
        auto status = cudaGetDevice(&prev);
        if (status != cudaSuccess) exit_device_error("peer experts: current device", cudaGetErrorString(status));
        if (prev != dev) {
            status = cudaSetDevice(dev);
            if (status != cudaSuccess) exit_device_error("peer experts: select owner", cudaGetErrorString(status));
            switched = true;
        }
    }
    ~On() { if (switched) cudaSetDevice(prev); }
};

/// #2666: `cudaDeviceCanAccessPeer` said yes and `cudaDeviceEnablePeerAccess` succeeded, and on a pair of GPUs behind a host bridge
/// (2x RTX A4000, "PHB" in nvidia-smi topo) `cudaMemcpyPeerAsync` then returned success having moved nothing: the peer's input rows
/// were zeros and the rows it sent back never arrived, so the first prompt's MoE output was garbage and the logits NaN.  Without
/// peer access enabled the same copies are right (the driver stages them).  So the pair is asked once, with a small copy each way,
/// whether the direct path really carries data.  true = both directions tested, exact and sufficiently fast.
/// Returns false when two CUDA GPUs sit behind separate PCIe root ports (PHB / SYS topology) without
/// NVLink / native P2P atomics. On such boards (e.g. Intel Xeon PHB + ACS, 2x RTX A4000) merely calling
/// cudaDeviceEnablePeerAccess + cudaMemcpyPeer can fault GPU 1's CUDA context (unspecified launch failure)
/// or stall at ~98 ms per copy. Skipping P2P upfront avoids poisoning the device and uses fast portable host staging.
bool p2p_topology_safe(int dev0, int dev1) {
    if (dev0 == dev1) return true;
    if (int np = 0; parse_peer_env_int("STRATA_PEER_NO_P2P", np) && np == 0) return true;
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    int atomic_ok = 0;
    if (cudaDeviceGetP2PAttribute(&atomic_ok, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) == cudaSuccess && atomic_ok) {
        return true;   // NVLink or true hardware P2P switch with native atomics
    }
    (void) cudaGetLastError();
#endif
#if defined(__linux__)
    auto ancestors = [](int d) -> std::vector<std::string> {
        char bdf[64] = {};
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const auto bus_status = hipDeviceGetPCIBusId(bdf, sizeof(bdf), d);
#else
        const auto bus_status = cudaDeviceGetPCIBusId(bdf, sizeof(bdf), d);
#endif
        if (bus_status != cudaSuccess) { (void) cudaGetLastError(); return {}; }
        for (char* p = bdf; *p; ++p) *p = (char) std::tolower((unsigned char) *p);
        std::string sys = std::string("/sys/bus/pci/devices/") + bdf;
        char resolved[PATH_MAX] = {};
        if (!realpath(sys.c_str(), resolved)) return {};
        std::vector<std::string> parts;
        std::string s(resolved);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t nxt = s.find('/', pos);
            if (nxt == std::string::npos) nxt = s.size();
            if (nxt > pos) parts.push_back(s.substr(pos, nxt - pos));
            pos = nxt + 1;
        }
        if (!parts.empty()) parts.pop_back();   // drop the GPU's own BDF
        return parts;
    };
    const auto a0 = ancestors(dev0), a1 = ancestors(dev1);
    if (!a0.empty() && !a1.empty()) {
        size_t common_bridges = 0;
        const size_t n = std::min(a0.size(), a1.size());
        for (size_t i = 0; i < n && a0[i] == a1[i]; ++i) {
            // PCI bridge components look like "0000:00:02.0" (contains ':' and '.'), whereas root complex is "pci0000:00"
            if (a0[i].find(':') != std::string::npos && a0[i].find('.') != std::string::npos) ++common_bridges;
        }
        if (common_bridges == 0) return false;   // PHB / NODE / SYS (no shared PCIe switch)
    }
#endif
    return true;
}

bool p2p_copies_data(int device) {
    constexpr size_t kN = 1 << 14;   // floats
    std::vector<float> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) h[i] = 1.0f + (float) ((i * 2654435761u) % 4093u);
    float* d[2] = {nullptr, nullptr};
    cudaStream_t st[2] = {nullptr, nullptr};
    const int dev[2] = {primary_device(), device};
    bool ok = true, tested = true;
    for (int k = 0; k < 2 && tested; ++k) {
        On on(dev[k]);
        if (cudaMalloc((void**) &d[k], kN * 4) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            tested = false;
        }
    }
    double copy_ms = 0.0;
    for (int dir = 0; dir < 2 && tested && ok; ++dir) {   // 0: primary -> peer, 1: peer -> primary
        const int from = dir == 0 ? 0 : 1, to = 1 - from;
        {
            On on(dev[from]);
            if (cudaMemcpyAsync(d[from], h.data(), kN * 4, cudaMemcpyHostToDevice, st[from]) != cudaSuccess ||
                cudaStreamSynchronize(st[from]) != cudaSuccess) { tested = false; break; }
        }
        {
            On on(dev[to]);
            // Exercise the nonblocking peer path once before measuring it. Clear the
            // warm-up data on the same stream: a no-op timed copy must still fail.
            if (cudaMemcpyPeerAsync(d[to], dev[to], d[from], dev[from], kN * 4, st[to]) != cudaSuccess ||
                cudaMemsetAsync(d[to], 0, kN * 4, st[to]) != cudaSuccess ||
                cudaStreamSynchronize(st[to]) != cudaSuccess) { tested = false; break; }
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyPeerAsync(d[to], dev[to], d[from], dev[from], kN * 4, st[to]) != cudaSuccess ||
                cudaStreamSynchronize(st[to]) != cudaSuccess) { tested = false; break; }
            copy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (cudaMemcpy(back.data(), d[to], kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { tested = false; break; }
        }
        ok = std::memcmp(back.data(), h.data(), kN * 4) == 0;
        if (copy_ms > 5.0) break;
    }
    for (int k = 0; k < 2; ++k) {
        On on(dev[k]);
        if (st[k] != nullptr) cudaStreamDestroy(st[k]);
        if (d[k] != nullptr) cudaFree(d[k]);
    }
    if (!tested) { cudaGetLastError(); return false; }
    if (!ok) return false;
    return copy_ms <= 2.0;   // reject stalling PCIe host-bridge P2P (~98 ms/copy) in favor of portable host staging
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
void free_dev(T*& p) {
    if (p != nullptr) { cudaFree(p); p = nullptr; }
}

template <typename T>
void free_host(T*& p) {
    if (p != nullptr) { cudaFreeHost((void*) p); p = nullptr; }
}

}  // namespace

PeerExperts::~PeerExperts() { close(); }

void PeerExperts::close() {
    if (device_ < 0) return;
    {
        On on(device_);
        if (stream_) if (const auto e = cudaStreamSynchronize(stream_); e != cudaSuccess)
            exit_device_error("peer experts: close with outstanding compute", cudaGetErrorString(e));
        if (refill_) if (const auto e = cudaStreamSynchronize(refill_); e != cudaSuccess)
            exit_device_error("peer experts: close with outstanding refill", cudaGetErrorString(e));
        cache_.close();
        free_dev(d_x_);
        free_dev(d_out_);
        free_dev(d_meta_);
        free_dev(d_q8_);
        free_dev(d_scratch_);
        free_host(h_x_);
        free_host(h_out_);
        free_host(h_meta_);
        free_dev(d_gate_vals_);
        free_host(h_gate_);
        if (refill_ev_) { cudaEventDestroy(refill_ev_); refill_ev_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
        if (refill_) { cudaStreamDestroy(refill_); refill_ = nullptr; }
    }
    d_sx_ = d_sh_ = nullptr;
    p2p_ = false;
    resident_ = 0;
    launched_rows_ = 0;
    launched_direct_ = false;
    res_.clear();
    n_layers_ = 0;
    n_expert_ = 0;
    pending_.clear();
    row_of_.clear();
    ticks_.clear();
    gate_landed_ = nullptr;
    gate_has_ = nullptr;
    gate_last_ = nullptr;
    device_ = -1;
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                       ExpertSource& src, int64_t n_layers, int64_t n_expert, int reserve_mib, int64_t max_slots,
                       std::string& err, bool* primary_complete) {
    if (primary_complete) *primary_complete = false;
    close();
    int count = 0;
    if (!ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device < 0 || device >= count || device == primary_device()) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const char* backend = "HIP";
        const char* vis_env = "HIP_VISIBLE_DEVICES";
#else
        const char* backend = "CUDA";
        const char* vis_env = "CUDA_VISIBLE_DEVICES";
#endif
        err = std::string("peer experts: ") + backend + " device " + std::to_string(device) + " is not a valid secondary GPU (" +
              std::to_string(count) + " devices, primary=" + std::to_string(primary_device()) + "; set " + vis_env + ")";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 ||
        (uint64_t) n_layers > (uint64_t) (std::numeric_limits<int32_t>::max)() / (uint64_t) n_expert) {
        err = "peer experts: invalid layer/expert dimensions";
        return false;
    }
    if (primary_complete && primary_covers_experts(n_layers, n_expert, primary.slots(),
            [&](int64_t l, int64_t e) { return primary.slot_of(l, e); })) {
        *primary_complete = true;
        return true;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    src_ = &src;
    res_.assign((size_t) (n_layers * n_expert), kNotResident);
    {   // direct access both ways (NVLink or another P2P path): the prompt path copies activations and results over it
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, primary_device(), device) != cudaSuccess) { (void) cudaGetLastError(); a = 0; }
        if (cudaDeviceCanAccessPeer(&b, device, primary_device()) != cudaSuccess) { (void) cudaGetLastError(); b = 0; }
        if (int np = 0; parse_peer_env_int("STRATA_PEER_NO_P2P", np) && np != 0) a = 0;   // test knob: pretend the pair has no P2P
        p2p_ = a && b;
        if (p2p_ && !p2p_topology_safe(primary_device(), device)) {
            std::fprintf(stderr, "strata: peer GPU %d: GPUs sit behind a PCIe host bridge (PHB/SYS, no shared PCIe switch or NVLink); "
                                 "using portable host-pinned staging instead of P2P (STRATA_PEER_NO_P2P=0 overrides)\n", device);
            p2p_ = false;
        }
        if (p2p_) {
            cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
            {
                On on0(primary_device());
                e0 = cudaDeviceEnablePeerAccess(device, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
            }
            {
                On on1(device);
                e1 = cudaDeviceEnablePeerAccess(primary_device(), 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
            }
            if (e0 != cudaSuccess || e1 != cudaSuccess) {
                if (e0 == cudaSuccess) { On q0(primary_device()); (void) cudaDeviceDisablePeerAccess(device); }
                if (e1 == cudaSuccess) { On q1(device); (void) cudaDeviceDisablePeerAccess(primary_device()); }
                (void) cudaGetLastError();
                p2p_ = false;
            }
            // recommend, never force: the direct path is used only if a test copy each way arrives exact (#2666)
            if (p2p_ && !p2p_copies_data(device)) {
                std::fprintf(stderr, "strata: peer GPU %d: peer access is enabled but a test copy between the two GPUs arrived wrong "
                                     "(a host bridge between them, no real P2P): the prompt path takes the host route instead "
                                     "(STRATA_PEER_NO_P2P=1 does that by hand)\n", device);
                { On q0(primary_device()); cudaDeviceDisablePeerAccess(device); cudaGetLastError(); }
                { On q1(device); cudaDeviceDisablePeerAccess(primary_device()); cudaGetLastError(); }
                p2p_ = false;
            }
        }
    }
    if (device >= 0 && device < kMaxTrackedPeerDevices) {
        g_peer_direct_for_dev[(size_t) device].store(direct_mode() ? 1u : 0u, std::memory_order_relaxed);
    }
    On on(device);
    device_ = device;
    // scratch first, so the slots take what is really left
    int64_t ff = strata::kernels::cpu::FF;
    if (lay.native)
        for (const auto& f : lay.fmt) ff = std::max<int64_t>(ff, f.n_ff);
    const size_t scratch = std::max<size_t>((size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, ff),
                                            strata::kernels::native_expert_scratch_bytes(CAP, ff));
    const bool alloc_ok =
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking), "refill stream", err) &&
        ck(cudaEventCreateWithFlags(&refill_ev_, cudaEventDisableTiming), "event", err) &&
        ck(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err) &&
        ck(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err) &&
        ck(cudaHostAlloc(&h_meta_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "plan staging", err) &&
        ck(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err) &&
        ck(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err) &&
        ck(cudaMalloc(&d_meta_, sizeof(Meta)), "plan", err) &&
        ck(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activations", err) &&
        ck(cudaMalloc(&d_scratch_, scratch), "scratch", err);
    if (!alloc_ok) { close(); return false; }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) ff), (int) ff);
    }

    // the pairs the primary does not hold, in rank order, as many as fit
    size_t free_b = 0, total_b = 0;
    if (!ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) { close(); return false; }
    const uint64_t reserve = (uint64_t) std::max(reserve_mib, 128) << 20;
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<int64_t> sizes;
    const size_t est_slots = max_slots > 0 ? std::min<size_t>((size_t) max_slots, ranked.size()) : ranked.size();
    pick.reserve(est_slots);
    sizes.reserve(est_slots);
    std::vector<uint8_t> picked(res_.size(), 0);
    uint64_t used = 0;
    for (const auto& pr : ranked) {
        if (pr.first < 0 || pr.first >= n_layers || pr.second < 0 || pr.second >= n_expert) continue;
        const size_t idx = (size_t) pr.first * (size_t) n_expert + (size_t) pr.second;
        if (picked[idx] || primary.slot_of(pr.first, pr.second) >= 0) continue;
        const uint64_t b = lay.blob_bytes(pr.first);
        if (lay.native && b > (std::numeric_limits<uint64_t>::max)() - 255ull) break;
        const uint64_t b256 = lay.native ? ((b + 255ull) & ~255ull) : lay.max_blob;
        if (b256 > budget || used > budget - b256) continue;
        if (max_slots > 0 && (int64_t) pick.size() >= max_slots) break;
        picked[idx] = 1;
        used += b256;
        pick.push_back(pr);
        sizes.push_back((int64_t) b);
    }
    if (pick.empty()) { err = "peer experts: no room or no expert left for the peer"; close(); return false; }
    const bool opened = lay.native ? cache_.open_sized(sizes, n_layers, n_expert, err)
                                   : cache_.open((int64_t) pick.size(), n_layers, n_expert, (int64_t) lay.max_blob, err);
    if (!opened) { err = "peer experts: " + err; close(); return false; }
    // open() zeroes the arena with cudaMemset on the legacy stream, which is not ordered against the non-blocking
    // refill stream: wait only on the legacy stream (avoiding a full device-wide sync stall)
    if (!ck(cudaStreamSynchronize(nullptr), "arena zeroing", err)) { close(); return false; }
    row_of_.reserve((size_t) CAP);
    const char* batch_env = std::getenv("STRATA_EXPERT_HELPER_BATCH_FILL");
    if (batch_env && std::strcmp(batch_env, "1") == 0) {
        if (!fill_helper_cache(cache_, src, pick, err)) { close(); return false; }
        for (const auto& [l,e] : pick)
            res_[(size_t) (l * n_expert + e)] = cache_.slot_of(l,e);
    } else {
    // mapped reads: advise the next kAhead pairs so their reads overlap
    constexpr size_t kAhead = 256;
    const bool advise = src.advise_pairs(pick.data(), (int64_t) std::min(kAhead, pick.size()));
    for (size_t i = 0; i < pick.size(); ++i) {
        const auto& pr = pick[i];
        if (advise && i + kAhead < pick.size()) (void) src.advise_pairs(&pick[i + kAhead], 1);
        const int32_t slot = cache_.admit(pr.first, pr.second);
        const uint8_t* b = src.blob(pr.first, pr.second);
        if (slot < 0 || b == nullptr || !cache_.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first))) {
            err = "peer experts: fill failed: " + err;
            close();
            return false;
        }
        res_[(size_t) (pr.first * n_expert + pr.second)] = slot;
    }
    }
    const auto& f0 = pick.front();
    if (!cache_.verify_slot(res_[(size_t) (f0.first * n_expert + f0.second)], src.blob(f0.first, f0.second), err,
                            (int64_t) lay.blob_bytes(f0.first))) {
        err = "peer experts: " + err;
        close();
        return false;
    }
    resident_ = (int64_t) pick.size();
    return true;
}

bool PeerExperts::direct_mode() {
    int v = 1;
    return !parse_peer_env_int("STRATA_PEER_DIRECT", v) || v != 0;
}

bool PeerExperts::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         const int32_t* kind, std::string& err, float* out) {
    struct Timer {
        double& acc;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    } timer{ms_launch};
    if (launched_rows_ != 0) { err = "peer experts: previous launch has not finished"; return false; }
    launched_direct_ = false;
    row_of_.clear();
    if (device_ < 0) { err = "peer experts: not open"; return false; }
    if (layer < 0 || layer >= n_layers_ || n_tok < 0 || k < 0 || (k > 0 && n_tok > CAP / k)) {
        err = "peer experts: invalid launch dimensions";
        return false;
    }
    const int64_t n = n_tok * k;
    if (n == 0) return true;
    if (x == nullptr || ids == nullptr || kind == nullptr) {
        err = "peer experts: null launch inputs";
        return false;
    }
    const bool direct = out != nullptr &&
        (device_ < kMaxTrackedPeerDevices
             ? g_peer_direct_for_dev[(size_t) device_].load(std::memory_order_relaxed) != 0
             : direct_mode());
    Meta& m = *(Meta*) h_meta_;
    // O(N) grouping via generation-stamped expert-id table, preserving routing order
    struct PeerGroupScratch {
        std::vector<uint32_t> seen_gen;
        std::vector<int32_t> eid_group;
        uint32_t gen = 0;
    };
    thread_local PeerGroupScratch gscratch;
    if (gscratch.seen_gen.size() < (size_t) n_expert_) {
        gscratch.seen_gen.assign((size_t) n_expert_, 0);
        gscratch.eid_group.assign((size_t) n_expert_, -1);
        gscratch.gen = 0;
    }
    if (++gscratch.gen == 0) {
        std::fill(gscratch.seen_gen.begin(), gscratch.seen_gen.end(), 0);
        gscratch.gen = 1;
    }
    const uint32_t gen = gscratch.gen;
    const int32_t* layer_res = res_.data() + (size_t) layer * (size_t) n_expert_;
    int32_t entry_group[CAP];
    int32_t gcount[CAP];
    int groups = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != 2) { entry_group[i] = -1; continue; }
        const int32_t eid = ids[i];
        if (eid < 0 || eid >= n_expert_) { err = "peer experts: expert id out of range"; return false; }
        int32_t g;
        if (gscratch.seen_gen[(size_t) eid] == gen) {
            g = gscratch.eid_group[(size_t) eid];
        } else {
            const int32_t slot = layer_res[(size_t) eid];
            if (slot < 0) { err = "peer experts: an entry was planned for the peer but is not resident"; return false; }
            g = groups++;
            gscratch.seen_gen[(size_t) eid] = gen;
            gscratch.eid_group[(size_t) eid] = g;
            m.ptr[g] = (unsigned long long) cache_.device_slot(slot);
            gcount[g] = 0;
        }
        entry_group[i] = g;
        ++gcount[g];
    }
    if (groups == 0) return true;
    int32_t gwrite[CAP];
    int rows = 0;
    for (int g = 0; g < groups; ++g) {
        m.start[g] = rows;
        gwrite[g] = rows;
        rows += gcount[g];
    }
    m.start[groups] = rows;
    if (!direct) row_of_.resize((size_t) rows);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t g = entry_group[i];
        if (g < 0) continue;
        const int32_t pos = gwrite[g]++;
        m.dst[pos] = pos;
        m.tok[pos] = (int32_t) (i / k);
        m.out_row[pos] = (int32_t) i;
        if (!direct) row_of_[(size_t) pos] = (int32_t) i;
    }
    m.count[0] = groups;
    m.count[1] = rows;
    const bool compact = compact_expert_transport_enabled();
    int64_t input_rows = n_tok;
    const float* input = direct ? x : h_x_;
    if (compact) {
        int32_t remap[CAP], used[CAP];
        input_rows = (int64_t) compact_expert_token_rows(m.tok, rows, n_tok, remap, used);
        if (input_rows <= 0) { err = "peer experts: invalid compact token plan"; return false; }
        if (input_rows < n_tok) {
            copy_expert_input_rows(h_x_, x, H, used, (size_t) input_rows);
            input = h_x_;
        } else if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * H) * sizeof(float));
    } else if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * H) * sizeof(float));
    Meta* dm = (Meta*) d_meta_;
    auto* dp = dm->ptr; auto* ds = dm->start; auto* dd = dm->dst; auto* dt = dm->tok;
    auto* dc = dm->count; auto* dr = dm->out_row;
    size_t meta_bytes = sizeof(Meta);
    if (compact) {
        const auto plan = ExpertTransportLayout::make(groups, rows, 4, direct);
        m.count[2] = m.count[3] = 0;
        plan.pack(h_meta_, m.ptr, m.start, m.dst, m.tok, m.count,
                  direct ? m.out_row : nullptr, groups, rows, 4);
        dp = plan.get<unsigned long long>(d_meta_, plan.ptr);
        ds = plan.get<int32_t>(d_meta_, plan.start);
        dd = plan.get<int32_t>(d_meta_, plan.dst);
        dt = plan.get<int32_t>(d_meta_, plan.tok);
        dc = plan.get<int32_t>(d_meta_, plan.count);
        dr = plan.get<int32_t>(d_meta_, plan.out_row);
        meta_bytes = plan.bytes;
    }
    On on(device_);
    const cudaStream_t s = stream_;
    auto fail_launch = [&]() {
        if (const auto fence = cudaStreamSynchronize(s); fence != cudaSuccess)
            exit_device_error("peer expert launch: outstanding DMA", cudaGetErrorString(fence));
        return false;
    };
    if (!ck(cudaMemcpyAsync(d_x_, input, (size_t) (input_rows * H) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err) ||
        !ck(cudaMemcpyAsync(d_meta_, h_meta_, meta_bytes, cudaMemcpyHostToDevice, s), "plan", err))
        return fail_launch();
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& f = lay.fmt[(size_t) layer];
        // APR: Hadamard-folded gate/up take H (s * x); d_x_ is this device's private copy, rotated in place
        if (f.had_gu) strata::kernels::hadamard_rows(d_x_, d_x_, input_rows, H, f.had_block, d_sx_, s);
        strata::kernels::quantize_q8_1_rows(d_x_, input_rows, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, dp, ds, dc, dd, dt, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
    } else {
        err = "peer experts: only native packs are supported";
        return fail_launch();
    }
    if (!ck(cudaGetLastError(), "expert kernel launch", err)) return fail_launch();
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            strata::kernels::scatter_rows_f32(d_out_, out, dr, rows, H, s);
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return fail_launch(); }
        experts_ += groups;
        entries_ += rows;
        launched_rows_ = rows;
        launched_direct_ = true;
        return true;
    }
    if (!ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * H * sizeof(float), cudaMemcpyDeviceToHost, s),
            "results", err))
        return fail_launch();
    experts_ += groups;
    entries_ += rows;
    launched_rows_ = rows;
    return true;
}

bool PeerExperts::finish(float* out, std::string& err) {
    if (launched_rows_ == 0) return true;
    ++launches;
    const auto t0 = std::chrono::steady_clock::now();
    {
        On on(device_);
        // spin on the stream (a blocking sync would sleep the pool thread and wake it late)
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
            strata_cpu_pause();
        }
        if (!ck(e, "finish", err)) { launched_rows_ = 0; return false; }
    }
    ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (launched_direct_) { launched_rows_ = 0; return true; }
    if (out == nullptr) { launched_rows_ = 0; err = "peer experts: null output buffer"; return false; }
    scatter_expert_output_rows(out, h_out_, H, row_of_.data(), row_of_.size());
    launched_rows_ = 0;
    return true;
}

bool PeerExperts::adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err) {
    if (device_ < 0 || !pending_.empty() || max_swaps <= 0) return true;
    if (usage == nullptr || res0 == nullptr || src_ == nullptr) { err = "peer experts: null adapt inputs"; return false; }
    const auto& lay = strata::kernels::cpu::expert_layout();
    struct Swap { float gain; int32_t layer, in, out; };
    thread_local std::vector<Swap> swaps;
    thread_local std::vector<std::pair<float, int32_t>> cand, vict;
    swaps.clear();
    if (cand.capacity() < (size_t) n_expert_) cand.reserve((size_t) n_expert_);
    if (vict.capacity() < (size_t) n_expert_) vict.reserve((size_t) n_expert_);
    for (int64_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert_;
        const int32_t* r0 = res0 + l * n_expert_;
        const int32_t* r1 = res_.data() + l * n_expert_;
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            const float ue = std::isfinite(u[e]) ? u[e] : 0.0f;
            if (r1[e] >= 0) vict.emplace_back(ue, e);
            else if (r0[e] < 0 && ue >= 2.0f) cand.emplace_back(ue, e);
        }
        if (cand.empty() || vict.empty()) continue;
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t) nc, cand.end(),
                          [](auto& a, auto& b) { return a.first > b.first; });
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    if (swaps.empty()) return true;
    if ((int) swaps.size() > max_swaps) {
        std::partial_sort(swaps.begin(), swaps.begin() + max_swaps, swaps.end(),
                          [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        swaps.resize((size_t) max_swaps);
    } else {
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    }
    const bool gated = gate_landed_ != nullptr && gate_has_ != nullptr && gate_last_ != nullptr;
    if (gated) {   // the copies go in layer order and each layer's landing raises the gate's counter
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.layer < b.layer; });
        gate_landed_->store(-1, std::memory_order_release);
        if (h_gate_ != nullptr) *h_gate_ = -1;
        gate_has_->assign((size_t) n_layers_, 0);
        *gate_last_ = -1;
    }
    On on(device_);
    int32_t issued_layer = -1;   // the layer whose copies are on the stream and not yet ticked
    auto tick = [&](int32_t layer) -> bool {
        if ((h_gate_ != nullptr
                 ? cudaMemcpyAsync((void*) h_gate_, d_gate_vals_ + layer, 4, cudaMemcpyDeviceToHost, refill_)
                 : cudaLaunchHostFunc(refill_, [](void* p) {
                auto* t = (Tick*) p;
                int32_t cur = t->counter->load(std::memory_order_relaxed);
                while (cur < t->layer && !t->counter->compare_exchange_weak(cur, t->layer, std::memory_order_release)) {}
            }, &ticks_[(size_t) layer])) == cudaSuccess)
            return true;
        (void) cudaGetLastError();
        // A failed callback can be replaced by a wait for this layer, not
        // a blanket signal for the later layers we have not submitted yet.
        if (!ck(cudaStreamSynchronize(refill_), "refill gate wait", err)) return false;
        if (h_gate_ != nullptr) *h_gate_ = layer;
        gate_landed_->store(layer, std::memory_order_release);
        return true;
    };
    for (const Swap& s : swaps) {
        const size_t in = (size_t) (s.layer * n_expert_ + s.in), out = (size_t) (s.layer * n_expert_ + s.out);
        const int32_t slot = res_[out];
        const uint8_t* b = src_->blob(s.layer, s.in);
        if (slot < 0 || b == nullptr) continue;
        if (gated && issued_layer >= 0 && issued_layer != s.layer && !tick(issued_layer)) {
            (void) cudaStreamSynchronize(refill_);
            if (h_gate_ != nullptr) *h_gate_ = (int32_t) n_layers_;
            gate_landed_->store((int32_t) n_layers_, std::memory_order_release);
            if (!pending_.empty()) (void) cudaEventRecord(refill_ev_, refill_);
            return false;
        }
        const size_t bb = (size_t) lay.blob_bytes(s.layer);
        if (bb > 0 && !cache_.fill_slot(slot, b, refill_, err, (int64_t) bb)) {
            (void) cudaStreamSynchronize(refill_);
            if (gated) {
                if (h_gate_ != nullptr) *h_gate_ = (int32_t) n_layers_;
                gate_landed_->store((int32_t) n_layers_, std::memory_order_release);
            }
            if (!pending_.empty()) (void) cudaEventRecord(refill_ev_, refill_);
            return false;
        }
        if (bb > 0) src_->note_async_read(b, refill_);
        if (gated) {
            (*gate_has_)[(size_t) s.layer] = 1;
            *gate_last_ = std::max(*gate_last_, s.layer);
            issued_layer = s.layer;
        }
        res_[out] = kNotResident;              // evicted now: the CPU computes it meanwhile
        pending_.emplace_back((int32_t) in, slot);
        ++swaps_;
    }
    if (gated && issued_layer >= 0 && !tick(issued_layer)) {
        (void) cudaStreamSynchronize(refill_);
        if (h_gate_ != nullptr) *h_gate_ = (int32_t) n_layers_;
        gate_landed_->store((int32_t) n_layers_, std::memory_order_release);
        if (!pending_.empty()) (void) cudaEventRecord(refill_ev_, refill_);
        return false;
    }
    if (!ck(cudaEventRecord(refill_ev_, refill_), "refill event", err)) {
        // No event means no future apply_pending() receipt. Retire all work
        // before publishing the successfully enqueued refills.
        const auto fence = cudaStreamSynchronize(refill_);
        if (fence != cudaSuccess) exit_device_error("peer experts: outstanding refill",cudaGetErrorString(fence));
        flip_pending();
        pending_.clear();
        return false;
    }
#if defined(_WIN32)
    // #2188: hand the copies and their landing signals to the GPU now (WDDM batches a stream's work until a driver
    // call flushes it, and the verify window only spins on the pinned int; Linux submits at once)
    if (gated && h_gate_ != nullptr && issued_layer >= 0) (void) cudaStreamQuery(refill_);
#endif
    return true;
}

volatile int32_t* PeerExperts::set_overlap_gate(std::atomic<int32_t>* landed, std::vector<uint8_t>* has, int32_t* last,
                                                bool copy_signal) {
    if (device_ < 0 || n_layers_ <= 0) return nullptr;
    gate_landed_ = landed;
    gate_has_ = has;
    gate_last_ = last;
    ticks_.resize((size_t) n_layers_);
    for (int64_t l = 0; l < n_layers_; ++l) ticks_[(size_t) l] = {landed, (int32_t) l};
    if (copy_signal && h_gate_ == nullptr) {
        On on(device_);
        std::vector<int32_t> iota((size_t) n_layers_);
        for (size_t i = 0; i < iota.size(); ++i) iota[i] = (int32_t) i;
        int32_t* vals = nullptr;
        void* hp = nullptr;
        if (cudaMalloc((void**) &vals, iota.size() * 4) == cudaSuccess &&
            cudaMemcpy(vals, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaHostAlloc(&hp, 64, cudaHostAllocPortable) == cudaSuccess) {
            *(volatile int32_t*) hp = -1;
            d_gate_vals_ = vals;
            h_gate_ = (volatile int32_t*) hp;
        } else {   // host functions then
            (void) cudaGetLastError();
            if (vals) cudaFree(vals);
        }
    }
    return h_gate_;
}

void PeerExperts::flip_pending() {
    for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot;
}

bool PeerExperts::apply_pending(bool wait) {
    if (pending_.empty()) return true;
    if (device_ < 0) return false;
    {
        On on(device_);
        const cudaError_t result = wait ? cudaEventSynchronize(refill_ev_) : cudaEventQuery(refill_ev_);
        if (!wait && result == cudaErrorNotReady) return true;
        if (result != cudaSuccess) {
            std::fprintf(stderr, "strata: peer refill event failed: %s\n", cudaGetErrorString(result));
            return false;
        }
    }
    flip_pending();
    pending_.clear();
    return true;
}

}  // namespace strata::core
