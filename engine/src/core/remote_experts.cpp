#include "strata/core/remote_experts.hpp"
#include "strata/core/expert_transport_plan.hpp"
#include "strata/core/expert_helper_fill.hpp"
#include "strata/core/expert_helper_plan.hpp"
#include "strata/core/helper_read_dedup.hpp"
#include "strata/core/device_error_exit.hpp"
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
constexpr int64_t CAP = strata::kernels::kWindowMaxT * std::max<int64_t>(1,strata::core::kCompiledGeometry.n_expert_used);   // the compiled routing geometry
constexpr uint64_t kRx7800XtSafeHipCapBytes = 14848ULL << 20;  // 14.50 GiB Safe HIP Cap
constexpr uint64_t kFreeMarginBytes = 512ULL << 20;            // WDDM / driver headroom
constexpr size_t kRowFloatBytes = (size_t) CAP * (size_t) H * sizeof(float);
constexpr size_t kInputFloatBytes = (size_t) strata::kernels::kWindowMaxT * (size_t) H * sizeof(float);
constexpr size_t kQ8ActBytes = (size_t) strata::kernels::kWindowMaxT * (size_t) (H / 32) * 36;
constexpr size_t kQ8ScaleBytes = (size_t) strata::kernels::kWindowMaxT * (size_t) (H / 32) * sizeof(float);

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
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
        if(previous!=device) {
            status = cudaSetDevice(device);
            if (status != cudaSuccess) {
                failed_step = "cudaSetDevice";
                previous=-1;
                return;
            }
        } else previous=-1;
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) {
        if(const auto e=cudaSetDevice(previous);e!=cudaSuccess)
            exit_device_error("remote experts: restore caller device",cudaGetErrorString(e));
    } }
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
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (remote_spin_enabled()) {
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
    if (!scope.ok) exit_device_error("remote experts: select owner for close",scope.error(device_).c_str());
    {
        if (stream_) if (const auto e = cudaStreamSynchronize(stream_); e != cudaSuccess)
            exit_device_error("remote experts: close with outstanding compute", cudaGetErrorString(e));
        if (read_stream_) if (const auto e = cudaStreamSynchronize(read_stream_); e != cudaSuccess)
            exit_device_error("remote experts: close with outstanding D2H", cudaGetErrorString(e));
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
    owned_rows_=0;
    compute_pending_ = launched_reduce_ = false;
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
    spin_=remote_spin_enabled();
    n_expert_ = experts;
    const auto& lay = strata::kernels::cpu::expert_layout();
    int64_t ff = FF;
    if (lay.native)
        for (const auto& f : lay.fmt) ff = (std::max)(ff, static_cast<int64_t>(f.n_ff));
    bool had_gu=false;
    if(lay.native)for(const auto& f:lay.fmt)had_gu|=f.had_gu;
    const size_t scratch=lay.native?strata::kernels::native_expert_scratch_bytes(CAP,ff):
        (size_t)strata::kernels::moe_hit_grouped_scratch_bytes(CAP,H,ff);
    const size_t meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    const bool trim=remote_env_flag("STRATA_REMOTE_ZERO_COPY_TRIM",false);
    const bool host_allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, kInputFloatBytes, cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, kRowFloatBytes, cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        check(cudaHostAlloc(&h_meta_, meta_bytes, cudaHostAllocPortable), "metadata staging", err, device);
    if(!host_allocated){close();return false;}
    auto resolve_aliases=[&]() {
        zero_copy_ = remote_env_flag("STRATA_REMOTE_ZEROCOPY",true) &&
                     cudaHostGetDevicePointer((void**)&z_x_,h_x_,0)==cudaSuccess && z_x_ &&
                     cudaHostGetDevicePointer((void**)&z_out_,h_out_,0)==cudaSuccess && z_out_;
        (void)cudaGetLastError();
    };
    if(trim)resolve_aliases();
    const bool allocated =
        ((trim && zero_copy_) || check(cudaMalloc((void**) &d_x_, kInputFloatBytes), "input", err, device)) &&
        ((trim && zero_copy_ && !remote_opt_) || check(cudaMalloc((void**) &d_out_, kRowFloatBytes), "result", err, device)) &&
        check(cudaMalloc((void**) &d_q8_, lay.native?kQ8ActBytes:size_t(strata::kernels::kWindowMaxT)*H), "activation", err, device) &&
        (lay.native || check(cudaMalloc((void**) &d_scales_, kQ8ScaleBytes), "activation scales", err, device)) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, meta_bytes), "group metadata", err, device) &&
        (!had_gu ||
         check(cudaMalloc((void**) &d_xr_, kInputFloatBytes), "rotated input", err, device));
    if (!allocated) { close(); return false; }
    if (!check(cudaStreamCreateWithFlags(&read_stream_, cudaStreamNonBlocking), "cache read stream", err, device)) {
        close();
        return false;
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) ff), (int) ff);
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // The measured 16-GiB gfx1101 WDDM limit is not a blanket cap for
    // 24/32-GiB cards, integrated GPUs or a different RDNA generation.
    cudaDeviceProp prop{};
    const bool target=cudaGetDeviceProperties(&prop,device)==cudaSuccess &&
        std::strncmp(prop.gcnArchName,"gfx1101",7)==0 &&
        total_bytes>=(15ull<<30) && total_bytes<=(16ull<<30);
    const uint64_t usable_bytes=target?std::min<uint64_t>(free_bytes,kRx7800XtSafeHipCapBytes):free_bytes;
#else
    const uint64_t usable_bytes = (uint64_t) free_bytes;
#endif
    const uint64_t budget=usable_bytes>kFreeMarginBytes?usable_bytes-kFreeMarginBytes:0;
    auto selection=select_helper_experts(ranked,layers,experts,slots,budget,auto_size,lay.native,
        lay.max_blob,&claimed,[&](int32_t l,int32_t e){return primary.peek_slot(l,e)>=0;},
        [&](int32_t l){return lay.blob_bytes(l);});
    auto& selected=selection.experts;
    const uint64_t needed=selection.bytes;
    if (selected.empty()) {
        err = dev_prefix(device) + (auto_size ? "no unclaimed expert fits with 512 MiB free"
                                              : "no unclaimed experts remain");
        close(); return false;
    }
    const auto& sizes=selection.native_sizes;
    if (exceeds_budget(needed, 0, kFreeMarginBytes, usable_bytes)) {
        err = dev_prefix(device) + "slots leave less than 512 MiB free; reduce --expert-cache-device" +
              std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = dev_prefix(device) + err; close(); return false; }
    if (!fill_helper_cache(cache_, source, selected, err)) {
        err = dev_prefix(device_) + err; close(); return false;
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

    if(!trim)resolve_aliases();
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
    if (compute_pending_) { err = dev_prefix(device_) + "previous helper window has not finished"; return false; }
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
    owned_rows_=n;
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
    int32_t gcount[CAP];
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
            gscratch.seen_gen[(size_t) e] = gen;
            if (slot < 0) {
                gscratch.eid_group[(size_t) e] = -1;
                continue;
            }
            group = (int32_t) group_id_.size();
            gscratch.eid_group[(size_t) e] = group;
            gcount[group] = 0;
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        if (group < 0) continue;
        owned_[(size_t) i] = 1;
        group_of_[(size_t) i] = group;
        ++gcount[group];
        ++computed_;
    }
    if (group_id_.empty()) return true;
    const size_t ng = group_id_.size();
    int32_t gwrite[CAP];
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
    const bool compact = compact_expert_transport_enabled();
    int64_t input_rows = n_tok;
    if (compact) {
        int32_t remap[strata::kernels::kWindowMaxT], used[strata::kernels::kWindowMaxT];
        input_rows = (int64_t) compact_expert_token_rows(tok_.data(), tok_.size(), n_tok, remap, used);
        if (input_rows <= 0) { err = dev_prefix(device_) + "invalid compact token plan"; return false; }
        copy_expert_input_rows(h_x_, x, H, used, (size_t) input_rows);
    } else std::memcpy(h_x_, x, (size_t) n_tok * (size_t) H * sizeof(float));
    const size_t x_bytes = (size_t) input_rows * (size_t) H * sizeof(float);
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    const bool reduce = remote_opt_ && remote_opt_->active();
    reduce_compact_ = false;
    reduce_packed_ = false;
    reduce_tokens_.clear();
    const size_t reduce_bytes = reduce ? remote_opt_->prepare(*this, meta + 1, compact, n_tok) : 0;
    auto* dm = (RemoteMeta*) d_meta_;
    d_ptr_ = dm->ptr; d_start_ = dm->start; d_dst_ = dm->dst;
    d_tok_ = dm->tok; d_count_ = &dm->count;
    size_t meta_bytes = sizeof(RemoteMeta);
    if (compact) {
        const auto plan = ExpertTransportLayout::make(ng, total_rows, 1, false);
        plan.pack(h_meta_, meta->ptr, meta->start, meta->dst, meta->tok, &meta->count,
                  nullptr, ng, total_rows, 1);
        if (reduce) std::memmove(static_cast<uint8_t*>(h_meta_) + plan.bytes, meta + 1,
                                 reduce_bytes);
        d_ptr_ = plan.get<unsigned long long>(d_meta_, plan.ptr);
        d_start_ = plan.get<int32_t>(d_meta_, plan.start);
        d_dst_ = plan.get<int32_t>(d_meta_, plan.dst);
        d_tok_ = plan.get<int32_t>(d_meta_, plan.tok);
        d_count_ = plan.get<int32_t>(d_meta_, plan.count);
        meta_bytes = plan.bytes;
    }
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
    auto fail_launch = [&]() {
        if (const auto fence = cudaStreamSynchronize(s); fence != cudaSuccess)
            exit_device_error("remote expert launch: outstanding DMA", cudaGetErrorString(fence));
        reset_pending();
        return false;
    };
    const bool staged =
        (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, x_bytes, cudaMemcpyHostToDevice, s), "copy input", err, device_)) &&
        check(cudaMemcpyAsync(d_meta_, h_meta_, meta_bytes + reduce_bytes,
                              cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
    if (!staged) return fail_launch();
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& fmt = lay.fmt[(size_t) layer];
        const float* xe = zero_copy_ ? z_x_ : d_x_;
        if (fmt.had_gu) {
            strata::kernels::hadamard_rows(xe, d_xr_, input_rows, H, fmt.had_block, d_sx_, s);
            xe = d_xr_;
        }
        strata::kernels::quantize_q8_1_rows(xe, input_rows, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scratch_,
                                               zero_copy_ && !reduce ? z_out_ : d_out_, s);
    } else {
        strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, input_rows * H, s);
        strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_,
                                               zero_copy_ && !reduce ? z_out_ : d_out_, s, (int) n_tok);
    }
    if (!check(cudaGetLastError(), "expert kernel launch", err, device_)) {
        return fail_launch();
    }
    const size_t output_rows = reduce
        ? (reduce_compact_ ? reduce_tokens_.size() : (size_t) n_tok)
        : dst_.size();
    const uint64_t compact_bytes = (uint64_t) output_rows * (uint64_t) H * sizeof(float);
    if (reduce) {
        if (!remote_opt_->reduce(*this, static_cast<uint8_t*>(d_meta_) + meta_bytes, err)) return fail_launch();
    } else if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
               "copy results", err, device_)) return fail_launch();
    compute_pending_ = true;
    launched_reduce_ = reduce;
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * (uint64_t) H * sizeof(float);
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    if (!compute_pending_) return true;
    if(launched_reduce_ && (!remote_opt_ || !remote_opt_->active())) {
        err=dev_prefix(device_)+"reduction ended before helper result was consumed";return false;
    }
    if(!launched_reduce_ && !out){err=dev_prefix(device_)+"finish: null output buffer";return false;}
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
#if defined(STRATA_USE_HIP)
    if (spin_) {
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
    compute_pending_ = false;
    if (launched_reduce_) {
        remote_opt_->accumulate(*this);
        return true;
    }
    scatter_expert_output_rows(out, h_out_, H, original_row_.data(), original_row_.size());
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
    if(n>1 && remote_env_flag("STRATA_REMOTE_READ_DEDUP",false)){
        thread_local std::vector<HelperReadSpan> spans;
        thread_local HelperReadDedup dedup;
        bool ready=false;
        try {
            spans.assign(n,{});
            ready=true;
        }catch(const std::bad_alloc&){}catch(const std::length_error&){}
        if(ready){
            for(size_t i=0;i<n;++i){
                if(!dst[i] || layers[i]<0 || (size_t)layers[i]>=layers_present_.size() ||
                   experts[i]<0 || experts[i]>=n_expert_)continue;
                const int32_t slot=cache_.peek_slot(layers[i],experts[i]);
                if(slot<0)continue;
                const auto bytes=(size_t)lay.blob_bytes(layers[i]);
                const auto* ptr=cache_.device_slot(slot);
                if(!bytes || bytes>cache_.slot_capacity(slot) || !ptr){ready=false;break;}
                spans[i]={ptr,dst[i],bytes};
            }
        }
        if(ready && dedup.prepare(spans)){
            bool queued=false,ok=true;
            for(size_t i=0;i<n;++i){
                const auto& x=spans[i];
                if(!x.bytes)continue;
                // Preserve the existing per-access cache statistics.
                (void)cache_.slot_of(layers[i],experts[i]);
                if(dedup.first[i]!=i)continue;
                queued=true; // an error may still have submitted work
                if(!check(cudaMemcpyAsync(x.dest,x.source,x.bytes,cudaMemcpyDeviceToHost,read_stream_),
                          "cache read",err,device_)){ok=false;break;}
                hit[i]=1;
            }
            if(queued && !check(cudaStreamSynchronize(read_stream_),"cache read wait",err,device_))
                exit_device_error("remote expert read: outstanding D2H",err.c_str());
            dedup.land(spans,hit);
            return ok;
        }
    }
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr || layers[i] < 0 || (size_t) layers[i] >= layers_present_.size() ||
            experts[i] < 0 || experts[i] >= n_expert_) continue;
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0) continue;
        const size_t bytes = (size_t) lay.blob_bytes(layers[i]);
        const auto* ptr=cache_.device_slot(slot);
        if (!bytes || bytes > cache_.slot_capacity(slot) || !ptr) {
            err = dev_prefix(device_) + "cache read: invalid resident byte extent";
            if (queued) if (const auto fence = cudaStreamSynchronize(read_stream_); fence != cudaSuccess)
                exit_device_error("remote expert read: outstanding D2H", cudaGetErrorString(fence));
            return false;
        }
        if (bytes > 0) {
            if (!check(cudaMemcpyAsync(dst[i], ptr, bytes, cudaMemcpyDeviceToHost, read_stream_),
                       "cache read", err, device_)) {
                if (const auto fence = cudaStreamSynchronize(read_stream_); fence != cudaSuccess)
                    exit_device_error("remote expert read: outstanding D2H", cudaGetErrorString(fence));
                return false;
            }
            queued = true;
        }
        hit[i] = 1;
    }
    if (queued && !check(cudaStreamSynchronize(read_stream_), "cache read wait", err, device_)) {
        exit_device_error("remote expert read: outstanding D2H", err.c_str());
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && layer >= 0 && layer <= INT32_MAX && expert >= 0 && expert <= INT32_MAX && !fallback_.pinned(layer,expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            if (h == nullptr || !h->holds(layer,e)) continue;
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
    thread_local std::vector<HelperReadBatch> batches;
    thread_local std::vector<uint8_t> got,served;
    thread_local std::vector<int32_t> ml,me;
    thread_local std::vector<uint8_t*> md;
    auto owner=[&](int32_t l,int32_t e) {
        if(fallback_.pinned(l,e))return helpers_.size();
        for(size_t k=0;k<helpers_.size();++k)
            if(helpers_[k]&&helpers_[k]->holds(l,e))return k;
        return helpers_.size();
    };
    try {
        if(!group_helper_reads(layers,experts,dst,n,helpers_.size(),owner,batches))
            return fallback_.copy_blobs(layers,experts,dst,n);
        served.assign(n,0);
        size_t max_group=0;
        for(const auto& b:batches)max_group=std::max(max_group,b.original.size());
        got.reserve(max_group);
        ml.reserve(n);me.reserve(n);md.reserve(n);
    }catch(const std::bad_alloc&){return fallback_.copy_blobs(layers,experts,dst,n);}
     catch(const std::length_error&){return fallback_.copy_blobs(layers,experts,dst,n);}
    uint64_t blobs=0,bytes=0;
    const auto& lay=strata::kernels::cpu::expert_layout();
    std::string err;
    for(size_t k=0;k<batches.size();++k) {
        auto& b=batches[k];
        if(b.original.empty())continue;
        got.resize(b.original.size());
        err.clear();
        if(!helpers_[k]->copy_cached_blobs(b.layers.data(),b.experts.data(),b.dst.data(),
                                           b.original.size(),got.data(),err))warn(err);
        for(size_t j=0;j<got.size();++j)if(got[j]) {
            served[b.original[j]]=1;
            ++blobs;bytes+=lay.blob_bytes(b.layers[j]);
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
