#include "strata/core/remote_experts.hpp"
#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/remote_expert_opt.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/platform/cpu_relax.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // a window's rows x top-10
constexpr uint64_t kRx7800XtSafeHipCapBytes = 14848ULL << 20;  // 14.50 GiB Safe HIP Cap
constexpr uint64_t kFreeMarginBytes = 512ULL << 20;            // WDDM / driver headroom
constexpr size_t kRowFloatBytes = (size_t) CAP * (size_t) H * sizeof(float);
constexpr size_t kQ8ActBytes = (size_t) CAP * (size_t) (H / 32) * 36;
constexpr size_t kQ8ScaleBytes = (size_t) CAP * (size_t) (H / 32) * sizeof(float);

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool align_up_256(uint64_t v, uint64_t& out) {
    if (v > std::numeric_limits<uint64_t>::max() - 255ULL) return false;
    out = (v + 255ULL) & ~255ULL;
    return true;
}

bool exceeds_budget(uint64_t needed, uint64_t add, uint64_t margin, uint64_t limit) {
    if (margin > limit) return true;
    const uint64_t avail = limit - margin;
    return needed > avail || add > avail - needed;
}

std::string dev_prefix(int device) {
    return "CUDA" + std::to_string(device) + " experts: ";
}

template <typename T>
void free_dev(T*& p) {
    if (p != nullptr) { cudaFree(p); p = nullptr; }
}

template <typename T>
void free_host(T*& p) {
    if (p != nullptr) { cudaFreeHost(p); p = nullptr; }
}

// Small enough to copy as one pinned buffer per layer. The kernels read the
// individual arrays through pointers into the same device allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    const char* failed_step = nullptr;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            previous = -1;
            failed_step = "cudaGetDevice";
            return;
        }
        status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            failed_step = "cudaSetDevice";
            return;
        }
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    std::string error(int device) const {
        return dev_prefix(device) + (failed_step ? failed_step : "device switch") +
               "(" + std::to_string(device) + ") failed: " + cudaGetErrorString(status) +
               " (CUDA error " + std::to_string((int) status) + ")";
    }
};

bool check(cudaError_t result, const char* what, std::string& err, int device) {
    if (result == cudaSuccess) return true;
    err = dev_prefix(device) + what + ": " + cudaGetErrorString(result);
    return false;
}

constexpr int kMaxTrackedRemoteDevices = 32;
std::array<std::atomic<uint8_t>, kMaxTrackedRemoteDevices> g_remote_spin_for_dev{};

bool remote_env_flag(const char* name, bool default_on) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_on;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 10);
    if (end != v && *end == '\0' && errno != ERANGE) return parsed != 0;
    return default_on;
}

bool remote_spin_enabled() {
    return remote_env_flag("STRATA_REMOTE_SPIN", true);
}

void refresh_remote_spin_flag(int device) {
    if (device >= 0 && device < kMaxTrackedRemoteDevices) {
        g_remote_spin_for_dev[(size_t) device].store(remote_spin_enabled() ? 1u : 0u, std::memory_order_relaxed);
    }
}
} // namespace

RemoteExperts::~RemoteExperts() { close(); }

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count) {
        err = dev_prefix(device) + "CUDA device is not visible";
        return false;
    }
    if (device == primary_device()) {
        err = dev_prefix(device) + "the helper cannot be the primary device (STRATA_PRIMARY_DEVICE)";
        return false;
    }
    refresh_remote_spin_flag(device);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (device < kMaxTrackedRemoteDevices
            ? g_remote_spin_for_dev[(size_t) device].load(std::memory_order_relaxed) != 0
            : remote_spin_enabled()) {
        cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    }
    cudaGetLastError();
#endif
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "preflight free memory", err, device)) return false;
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

void RemoteExperts::close() {
    if (device_ < 0) return;
    std::lock_guard<std::mutex> read_lock(read_mu_);
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_ != nullptr) cudaStreamSynchronize(stream_);
        if (read_stream_ != nullptr) cudaStreamSynchronize(read_stream_);
    }
    cache_.close();
    free_dev(d_x_);
    free_dev(d_out_);
    free_dev(d_q8_);
    free_dev(d_scales_);
    free_dev(d_xr_);
    free_dev(d_scratch_);
    free_dev(d_meta_);
    free_host(h_x_);
    free_host(h_out_);
    free_host(h_meta_);
    if (stream_ != nullptr) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    if (read_stream_ != nullptr) { cudaStreamDestroy(read_stream_); read_stream_ = nullptr; }
    device_ = -1;
    stream_ = nullptr;
    read_stream_ = nullptr;
    h_x_ = h_out_ = d_x_ = d_out_ = nullptr;
    z_x_ = z_out_ = nullptr;
    zero_copy_ = false;
    groups_ = 0;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_xr_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    d_scratch_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_ptr_ = nullptr;
    original_row_.clear();
    layers_present_.clear();
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {
    close();
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    uint64_t total_pairs = 0;
    if (device < 0 || device >= count || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 ||
        !checked_mul_u64((uint64_t) layers, (uint64_t) experts, total_pairs) ||
        total_pairs > (uint64_t) std::numeric_limits<size_t>::max() ||
        claimed.size() != (size_t) total_pairs ||
        device == primary_device()) {
        err = dev_prefix(device) + "need the device, ranked experts and positive slot count";
        return false;
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    device_ = device;
    n_expert_ = experts;
    const auto& lay = strata::kernels::cpu::expert_layout();
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // RX 7800 XT (gfx1101) Win11 WDDM Safe HIP Cap awareness: never exceed 14848 MiB.
    const uint64_t usable_bytes = (std::min)(static_cast<uint64_t>(free_bytes), kRx7800XtSafeHipCapBytes);
#else
    const uint64_t usable_bytes = (uint64_t) free_bytes;
#endif
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve(static_cast<size_t>((std::min)(static_cast<uint64_t>(slots), total_pairs)));
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) < 0 && !claimed[index] && !picked[index]) {
            uint64_t bytes = lay.max_blob;
            if (lay.native && !align_up_256((uint64_t) lay.blob_bytes(pair.first), bytes)) break;
            if (auto_size && exceeds_budget(needed, bytes, kFreeMarginBytes, usable_bytes)) break;
            if (bytes > std::numeric_limits<uint64_t>::max() - needed) break;
            selected.push_back(pair);
            needed += bytes;
            picked[index] = 1;
            if ((int) selected.size() >= slots) break;
        }
    }
    if (selected.empty()) {
        err = dev_prefix(device) + (auto_size ? "no unclaimed expert fits with 512 MiB free"
                                              : "no unclaimed experts remain");
        close(); return false;
    }
    std::vector<int64_t> sizes;
    if (lay.native) {
        sizes.reserve(selected.size());
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first));
    }
    if (exceeds_budget(needed, 0, kFreeMarginBytes, usable_bytes)) {
        err = dev_prefix(device) + "slots leave less than 512 MiB free; reduce --expert-cache-device" +
              std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = dev_prefix(device) + err; close(); return false; }
    for (const auto& pair : selected) {
        const int32_t slot = cache_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
        if (slot < 0 || blob == nullptr ||
            !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first))) {
            err = dev_prefix(device) + (err.empty() ? "cache fill failed" : err);
            close(); return false;
        }
    }
    const auto& first = selected.front();
    const uint8_t* verify_blob = source.blob(first.first, first.second);
    if (verify_blob == nullptr ||
        !cache_.verify_slot(cache_.slot_of(first.first, first.second), verify_blob,
                            err, (int64_t) lay.blob_bytes(first.first))) {
        if (verify_blob == nullptr) err = "missing expert blob during verify";
        err = dev_prefix(device) + err;
        close(); return false;
    }

    int64_t ff = FF;
    if (lay.native)
        for (const auto& f : lay.fmt) ff = (std::max)(ff, static_cast<int64_t>(f.n_ff));
    const size_t scratch = (std::max)(
        (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, ff),
        strata::kernels::native_expert_scratch_bytes(CAP, ff));
    const size_t meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, kRowFloatBytes, cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, kRowFloatBytes, cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        check(cudaHostAlloc(&h_meta_, meta_bytes, cudaHostAllocPortable), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_x_, kRowFloatBytes), "input", err, device) &&
        check(cudaMalloc((void**) &d_out_, kRowFloatBytes), "result", err, device) &&
        check(cudaMalloc((void**) &d_q8_, kQ8ActBytes), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, kQ8ScaleBytes), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, meta_bytes), "group metadata", err, device) &&
        (!strata::kernels::cpu::hadamard_spec().any() ||
         check(cudaMalloc((void**) &d_xr_, kRowFloatBytes), "rotated input", err, device));
    if (!allocated) { close(); return false; }
    if (!check(cudaStreamCreateWithFlags(&read_stream_, cudaStreamNonBlocking), "cache read stream", err, device)) {
        close();
        return false;
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) ff), (int) ff);
    }
    refresh_remote_spin_flag(device);
    zero_copy_ = remote_env_flag("STRATA_REMOTE_ZEROCOPY", true) &&
                 cudaHostGetDevicePointer((void**) &z_x_, h_x_, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &z_out_, h_out_, 0) == cudaSuccess;
    cudaGetLastError();
    auto* meta = (RemoteMeta*) d_meta_;
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    owned_.resize(CAP);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err) {
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    uint64_t n_u64 = 0;
    if (x == nullptr || ids == nullptr || n_tok <= 0 || k <= 0 ||
        !checked_mul_u64((uint64_t) n_tok, (uint64_t) k, n_u64) ||
        n_u64 > (uint64_t) CAP || n_tok > strata::kernels::kWindowMaxT ||
        k != (int) strata::core::kCompiledGeometry.n_expert_used ||
        layer < 0 || (size_t) layer >= layers_present_.size() || device_ < 0) {
        err = dev_prefix(device_) + "invalid layer, routing width, null buffer, or window size";
        return false;
    }
    const int64_t n = (int64_t) n_u64;
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    groups_ = 0;
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
    if (!layers_present_[(size_t) layer]) return true;
    struct RemoteGroupScratch {
        std::vector<uint32_t> seen_gen;
        std::vector<int32_t> eid_group;
        uint32_t gen = 0;
    };
    thread_local RemoteGroupScratch gscratch;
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
    const int32_t* layer_primary_res = primary_res ? (primary_res + (size_t) layer * (size_t) n_expert_) : nullptr;
    const uint64_t computed_before = computed_;
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_ ||
            (layer_primary_res && layer_primary_res[(size_t) e] >= 0)) continue;
        int32_t group = -1;
        if (gscratch.seen_gen[(size_t) e] == gen) {
            group = gscratch.eid_group[(size_t) e];
        } else {
            const int32_t slot = cache_.slot_of(layer, e);
            if (slot < 0) continue;
            group = (int32_t) group_id_.size();
            gscratch.seen_gen[(size_t) e] = gen;
            gscratch.eid_group[(size_t) e] = group;
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        owned_[(size_t) i] = 1;
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    const size_t ng = group_id_.size();
    int32_t gcount[CAP];
    int32_t gwrite[CAP];
    std::memset(gcount, 0, ng * sizeof(int32_t));
    for (int64_t i = 0; i < n; ++i) {
        const int32_t g = group_of_[(size_t) i];
        if (g >= 0) ++gcount[(size_t) g];
    }
    start_.resize(ng + 1);
    int32_t total_rows = 0;
    for (size_t g = 0; g < ng; ++g) {
        start_[g] = total_rows;
        gwrite[g] = total_rows;
        total_rows += gcount[g];
    }
    start_[ng] = total_rows;
    original_row_.resize((size_t) total_rows);
    dst_.resize((size_t) total_rows);
    tok_.resize((size_t) total_rows);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t g = group_of_[(size_t) i];
        if (g < 0) continue;
        const int32_t pos = gwrite[(size_t) g]++;
        original_row_[(size_t) pos] = (int32_t) i;
        dst_[(size_t) pos] = pos;
        tok_[(size_t) pos] = (int32_t) (i / k);
    }
    const size_t x_bytes = (size_t) n_tok * (size_t) H * sizeof(float);
    std::memcpy(h_x_, x, x_bytes);
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    const bool reduce = remote_opt_ && remote_opt_->active();
    if (reduce) remote_opt_->prepare(*this, meta + 1);
    auto reset_pending = [&]() {
        groups_ = 0;
        group_id_.clear();
        original_row_.clear();
        std::fill(owned_.begin(), owned_.begin() + n, 0);
        computed_ = computed_before;
    };
    DeviceScope scope(device_);
    if (!scope.ok) { reset_pending(); err = scope.error(device_); return false; }
    groups_ = (int32_t) group_id_.size();
    const cudaStream_t s = stream_;
    const bool staged =
        (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, x_bytes, cudaMemcpyHostToDevice, s), "copy input", err, device_)) &&
        check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta) + (reduce ? remote_opt_->metadata_bytes() : 0),
                              cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
    if (!staged) { reset_pending(); return false; }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& fmt = lay.fmt[(size_t) layer];
        const float* xe = zero_copy_ ? z_x_ : d_x_;
        if (fmt.had_gu) {
            strata::kernels::hadamard_rows(xe, d_xr_, n_tok, H, fmt.had_block, d_sx_, s);
            xe = d_xr_;
        }
        strata::kernels::quantize_q8_1_rows(xe, n_tok, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scratch_,
                                               zero_copy_ && !reduce ? z_out_ : d_out_, s);
    } else {
        strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
        strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_,
                                               zero_copy_ && !reduce ? z_out_ : d_out_, s, (int) n_tok);
    }
    if (!check(cudaGetLastError(), "expert kernel launch", err, device_)) {
        reset_pending();
        return false;
    }
    const uint64_t compact_bytes = (uint64_t) (reduce ? (size_t) n_tok : dst_.size()) * (uint64_t) H * sizeof(float);
    if (reduce) {
        if (!remote_opt_->reduce(*this, (RemoteMeta*) d_meta_ + 1, err)) { reset_pending(); return false; }
    } else if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
               "copy results", err, device_)) { reset_pending(); return false; }
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * (uint64_t) H * sizeof(float);
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    if (group_id_.empty()) return true;
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
#if defined(STRATA_USE_HIP)
    const bool spin = (device_ >= 0 && device_ < kMaxTrackedRemoteDevices)
                          ? (g_remote_spin_for_dev[(size_t) device_].load(std::memory_order_relaxed) != 0)
                          : remote_spin_enabled();
    if (spin) {
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
            strata_cpu_pause();
        }
        if (!check(e, "finish", err, device_)) return false;
    } else if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) {
        return false;
    }
#else
    if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) return false;
#endif
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (remote_opt_ && remote_opt_->active()) { remote_opt_->accumulate(*this); return true; }
    if (out == nullptr) { err = dev_prefix(device_) + "finish: null output buffer"; return false; }
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * (size_t) H, h_out_ + i * (size_t) H, (size_t) H * sizeof(float));
    return true;
}

bool RemoteExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst,
                                      size_t n, uint8_t* hit, std::string& err) {
    if (n == 0) return true;
    if (hit == nullptr || layers == nullptr || experts == nullptr || dst == nullptr) {
        err = dev_prefix(device_) + "copy_cached_blobs: null argument";
        return false;
    }
    std::fill(hit, hit + n, 0);
    std::lock_guard<std::mutex> lock(read_mu_);
    if (device_ < 0 || read_stream_ == nullptr) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr || layers[i] < 0 || (size_t) layers[i] >= layers_present_.size() ||
            experts[i] < 0 || experts[i] >= n_expert_) continue;
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0) continue;
        const size_t bytes = (size_t) lay.blob_bytes(layers[i]);
        if (bytes > 0) {
            if (!check(cudaMemcpyAsync(dst[i], cache_.device_slot(slot), bytes, cudaMemcpyDeviceToHost, read_stream_),
                       "cache read", err, device_)) {
                if (cudaStreamSynchronize(read_stream_) != cudaSuccess) std::fill(hit, hit + n, 0);
                return false;
            }
            queued = true;
        }
        hit[i] = 1;
    }
    if (queued && !check(cudaStreamSynchronize(read_stream_), "cache read wait", err, device_)) {
        std::fprintf(stderr, "strata: %s (asynchronous D2H drain failed)\n", err.c_str());
        std::fill(hit, hit + n, 0);
        return false;
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && layer >= 0 && layer <= INT32_MAX && expert >= 0 && expert <= INT32_MAX && from_helper(layer, expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            if (h == nullptr) continue;
            uint8_t got = 0;
            const bool ok = h->copy_cached_blobs(&l, &e, &d, 1, &got, err);
            if (got) {
                helper_blobs_.fetch_add(1, std::memory_order_relaxed);
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer),
                                        std::memory_order_relaxed);
                return true;
            }
            if (!ok) break;
        }
        warn(err);
    }
    return fallback_.copy_blob(layer, expert, dst);
}

bool RemotePrefillSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (n == 0) return true;
    if (layers == nullptr || experts == nullptr || dst == nullptr) return false;
    if (helpers_.empty()) return fallback_.copy_blobs(layers, experts, dst, n);
    thread_local std::vector<int32_t> hl, he;
    thread_local std::vector<uint8_t*> hd;
    thread_local std::vector<size_t> idx;
    thread_local std::vector<uint8_t> got;
    thread_local std::vector<uint8_t> served;
    thread_local std::vector<int32_t> ml, me;
    thread_local std::vector<uint8_t*> md;
    thread_local std::vector<int> which;
    which.assign(n, -1);
    bool any_helper = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        for (size_t k = 0; k < helpers_.size(); ++k)
            if (helpers_[k] != nullptr && helpers_[k]->holds(layers[i], experts[i])) {
                which[i] = (int) k;
                any_helper = true;
                break;
            }
    }
    if (!any_helper) return fallback_.copy_blobs(layers, experts, dst, n);
    served.assign(n, 0);
    uint64_t blobs = 0, bytes = 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::string err;
    for (size_t k = 0; k < helpers_.size(); ++k) {
        if (helpers_[k] == nullptr) continue;
        hl.clear(); he.clear(); hd.clear(); idx.clear();
        for (size_t i = 0; i < n; ++i)
            if (which[i] == (int) k) {
                hl.push_back(layers[i]); he.push_back(experts[i]); hd.push_back(dst[i]); idx.push_back(i);
            }
        if (hl.empty()) continue;
        got.assign(hl.size(), 0);
        err.clear();
        if (!helpers_[k]->copy_cached_blobs(hl.data(), he.data(), hd.data(), hl.size(), got.data(), err)) warn(err);
        for (size_t j = 0; j < got.size(); ++j)
            if (got[j]) {
                served[idx[j]] = 1;
                ++blobs;
                bytes += lay.blob_bytes(hl[j]);
            }
    }
    if (blobs != 0) {
        helper_blobs_.fetch_add(blobs, std::memory_order_relaxed);
        helper_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    ml.clear(); me.clear(); md.clear();
    for (size_t i = 0; i < n; ++i)
        if (!served[i]) { ml.push_back(layers[i]); me.push_back(experts[i]); md.push_back(dst[i]); }
    if (ml.empty()) return true;
    return fallback_.copy_blobs(ml.data(), me.data(), md.data(), ml.size());
}

void RemotePrefillSource::warn(const std::string& err) {
    if (err.empty() || warned_.exchange(true)) return;
    std::fprintf(stderr, "prefill: a helper cache read failed (%s); the file source fills that blob instead\n",
                 err.c_str());
}
} // namespace strata::core
