#include "strata/core/native_head.hpp"
#include "strata/core/bf16_head_upload.hpp"
#include "strata/core/head_row_transfer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/verify_logit_replay.hpp"
#include "strata/prefill/swift_embedding.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/kernels/head_screen_2bit.hpp"
#include "strata/kernels/head_screen_math.hpp"
#include "strata/kernels/swift_q6_pack.hpp"
#include "strata/kernels/cpu/swift_roster.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strata::core {

namespace {
using ScopedDev = OnDevice;

struct UploadStream {
    cudaStream_t s = nullptr;
    UploadStream() {
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            s = nullptr;
        }
    }
    ~UploadStream() {
        if (s != nullptr) (void) cudaStreamDestroy(s);
    }
    cudaError_t sync() const {
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaSuccess) return cudaSuccess;
        if (q != cudaErrorNotReady) return q;
        return cudaStreamSynchronize(s);
    }
};

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

bool env_nonzero(const char* name) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return false;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0 ||
        std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0 ||
        std::strcmp(s, "no") == 0 || std::strcmp(s, "NO") == 0) {
        return false;
    }
    return true;
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
bool env_int_nonzero(const char* name) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return end != s && errno == 0 && v != 0;
}
#endif
bool env_head_host()     { return env_nonzero("STRATA_HEAD_HOST"); }
bool env_head_host_off() { return env_nonzero("STRATA_HEAD_HOST_OFF"); }
bool env_embed_vram() {
    const char* s = std::getenv("STRATA_EMBED_VRAM");
    return s != nullptr && std::strcmp(s, "1") == 0;
}

// Match the trunk metadata and all expert shapes/types, not a filename.
bool swift_head_model(const strata::GgufModel& model) {
    using namespace strata::kernels;
    const auto* arch = model.meta().get("general.architecture");
    const auto* layers = model.meta().get("qwen4exp.block_count");
    if (!arch || arch->s != "qwen4exp" || !layers || !strata::meta_is_int_type(layers->type) ||
        layers->u != cpu::kSwiftIq3XxsRoster.size()) return false;
    constexpr const char* roles[]{"gate", "up", "down"};
    for (size_t l = 0; l < cpu::kSwiftIq3XxsRoster.size(); ++l) {
        for (int r = 0; r < 3; ++r) {
            char key[64];
            std::snprintf(key, sizeof(key), "blk.%zu.ffn_%s_exps.weight", l, roles[r]);
            const auto* t = model.find(key);
            if (!t || t->type != uint32_t(cpu::kSwiftIq3XxsRoster[l][r]) || t->shape.size() != 3 ||
                t->shape[0] != (r == 2 ? 512u : 2048u) || t->shape[1] != (r == 2 ? 2048u : 512u) ||
                t->shape[2] != 256) return false;
        }
    }
    return true;
}

bool current_device_spill_allowed() {
    constexpr int kMaxCachedDevices = 32;
    // 0 = uncached, 1 = disallowed, 2 = allowed
    static std::atomic<int8_t> s_cache[kMaxCachedDevices]{};
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0) {
        (void) cudaGetLastError();
        return false;
    }
    if (d < kMaxCachedDevices) {
        const int8_t cached = s_cache[d].load(std::memory_order_acquire);
        if (cached != 0) return cached == 2;
    }
    cudaDeviceProp pr{};
    if (cudaGetDeviceProperties(&pr, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool allowed = strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0);
    if (d < kMaxCachedDevices) {
        s_cache[d].store(allowed ? int8_t(2) : int8_t(1), std::memory_order_release);
    }
    return allowed;
}
}  // namespace

bool lm_head_nt_stream_enabled() noexcept   { return strata::kernels::lm_head_nt_stream_enabled(); }
bool lm_head_wave32_opt_enabled() noexcept  { return strata::kernels::lm_head_wave32_opt_enabled(); }
bool vhead_bitplane_fast_enabled() noexcept { return strata::kernels::vhead_bitplane_fast_enabled(); }

bool NativeHead::should_stream_nt() const noexcept {
    return loaded() && lm_head_nt_stream_enabled() && bytes_ >= kNtStreamThresholdBytes;
}

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    {
        ScopedDev owner(device_);
        if (bitplane_) { kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; }
        if (head_screen_2bit_) { kernels::head_screen_2bit_destroy(head_screen_2bit_); head_screen_2bit_ = nullptr; }
    }
    if (peer_device_ >= 0) {
        ScopedDev on1(peer_device_);
        if (peer_stream_) (void) cudaStreamSynchronize((cudaStream_t) peer_stream_);
        if (ev_done_) { cudaEventDestroy((cudaEvent_t) ev_done_); ev_done_ = nullptr; }
        if (peer_stream_) { cudaStreamDestroy((cudaStream_t) peer_stream_); peer_stream_ = nullptr; }
        if (peer_weights_) { cudaFree(peer_weights_); peer_weights_ = nullptr; }
        if (peer_xq_) { cudaFree(peer_xq_); peer_xq_ = nullptr; }
        if (peer_xil_) { cudaFree(peer_xil_); peer_xil_ = nullptr; }
        if (peer_logits_) { cudaFree(peer_logits_); peer_logits_ = nullptr; }
        if (peer_arg_scratch_) { cudaFree(peer_arg_scratch_); peer_arg_scratch_ = nullptr; }
        if (peer_max_val_) { cudaFree(peer_max_val_); peer_max_val_ = nullptr; }
        if (peer_max_idx_) { cudaFree(peer_max_idx_); peer_max_idx_ = nullptr; }
        if (peer_nf_) { cudaFree(peer_nf_); peer_nf_ = nullptr; }
        (void) cudaGetLastError();
    }
    {
        ScopedDev on0(device_);  // no-op when device_ < 0
        if (ev_in_) { cudaEventDestroy((cudaEvent_t) ev_in_); ev_in_ = nullptr; }
        if (max_val0_) { cudaFree(max_val0_); max_val0_ = nullptr; }
        if (max_idx0_) { cudaFree(max_idx0_); max_idx0_ = nullptr; }
        if (max_val1_) { cudaFree(max_val1_); max_val1_ = nullptr; }
        if (max_idx1_) { cudaFree(max_idx1_); max_idx1_ = nullptr; }
        if (nf1_) { cudaFree(nf1_); nf1_ = nullptr; }
        if (weights_) {
            strata::kernels::native_q6_k_unpack(weights_);
            strata::kernels::native_q8_0_sm60_release(weights_);
        }
        if (scratch_il_) cudaFree(scratch_il_);
        if (scratch_) cudaFree(scratch_);
        if (host_) cudaFreeHost(host_);   // the mapped-host fallback (weights_ is its device alias)
        else if (weights_) cudaFree(weights_);
        if (device_ >= 0) (void) cudaGetLastError();
    }
    scratch_il_ = nullptr;
    scratch_ = nullptr;
    weights_ = nullptr;
    host_ = nullptr;
    peer_device_ = -1;
    split_rows0_ = split_rows1_ = max_split_t_ = 0;
    peer_weights_ = peer_stream_ = ev_in_ = ev_done_ = nullptr;
    peer_xq_ = peer_xil_ = peer_arg_scratch_ = nullptr;
    peer_logits_ = max_val0_ = max_val1_ = peer_max_val_ = nullptr;
    max_idx0_ = max_idx1_ = peer_max_idx_ = nullptr;
    nf1_ = peer_nf_ = nullptr;
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
    device_ = -1;
    pending_q6_inplace_ = pending_swift_q6_rows_ = packed_bound_ = false;
}

namespace {
// One physical output binding for capacity estimates and actual uploads. The source
// wire image need not have the same width as its explicitly selected runtime image.
struct OutputBinding {
    const TensorInfo* tensor{};
    size_t shard{};
    int type{};
    bool convert{};
    uint64_t bytes{};
};
bool bind_output(const GgufModel& model, int64_t in, int64_t out, OutputBinding& b, std::string& err) {
    b.tensor = model.find("output.weight", &b.shard);
    const auto* t = b.tensor;
    if (!t || t->shape.size()!=2 || !t->shape[0] || t->shape[0]>INT_MAX || t->shape[0]%256 ||
        !t->shape[1] || t->shape[1]>INT_MAX || (in > 0 && uint64_t(in)!=t->shape[0]) ||
        (out > 0 && uint64_t(out)!=t->shape[1])) { err = "native head: invalid output.weight shape"; return false; }
    b.convert = t->type==30 && kernels::head_screen::enabled(std::getenv("STRATA_HEAD_BF16_Q8"));
    b.type = b.convert ? 8 : static_cast<int>(t->type);
    if (!kernels::native_mmvq_supported(b.type)) { err = "native head: unsupported output.weight type"; return false; }
    b.bytes = kernels::native_mmvq_weight_bytes(b.type, int(t->shape[0]), int(t->shape[1]));
    const uint64_t physical = b.convert ? t->shape[0]*t->shape[1]*2 : b.bytes;
    const auto& file = model.shard(b.shard);
    if (!b.bytes || t->offset%file.alignment() || tensor_wire_payload_bytes(*t)!=physical ||
        !file.payload_range_in_bounds(t->offset,physical)) {
        err = "native head: truncated or inconsistent output.weight payload"; return false;
    }
    return true;
}
}
// #12182: dimensions from the actual output shard, no tensor transfer. The
// planner prices a suffix head separately only when the drafter is elsewhere.
bool NativeHead::split_head_budget(const std::vector<std::string>& shards, const GgufSplitValidation* prior,
                                   uint64_t& out, std::string& err) {
    try {
        const auto model = strata::GgufModel::native_weights(shards, prior);
        OutputBinding binding;
        if (!bind_output(model, 0, 0, binding, err)) return false;
        const auto* t = binding.tensor;
        const int type = binding.type;
        const uint64_t raw = binding.bytes;
        // Non-inplace packing allocates four 256-aligned planes (at most
        // three gaps). In-place uses the loader's 1 KiB pad; a non-inplace
        // fallback is optional in finalize_q6_pack and may refuse on OOM.
        out = raw;
        if (type==14 && strata::kernels::native_q6_k_packed_enabled()) {
            if (strata::kernels::native_q6_k_packed_inplace_enabled()) out += 1024;
            else {
                const uint64_t nb=(t->shape[0]/256)*t->shape[1];
                const auto align=[](uint64_t x){return (x+255)&~uint64_t(255);};
                out += align(align(align(nb*128)+nb*64)+nb*16)+nb*2;
            }
        }
        // Both activation workspaces belong to the head owner, not the drafter's card.
        // Optional interleaving may later decline its allocation; price its planned peak.
        out += kernels::native_q8_1_bytes(int(t->shape[0]), kBatchScratchCols);
        out += kernels::native_q8_1_il_bytes(int(t->shape[0]), kBatchScratchCols);
        return true;
    } catch (const std::exception& ex) { err=std::string("split planner: ")+ex.what(); return false; }
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
                      int peer_device, const GgufSplitValidation* prior) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it.
        const auto model = strata::GgufModel::native_weights(shards, prior);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        OutputBinding binding;
        if (!bind_output(model, n_in, n_out, binding, err)) return false;
        const auto* tensor = binding.tensor;
        const auto& gguf = model.shard(binding.shard);
        const bool convert_bf16 = binding.convert;
        const int effective = binding.type;
        const uint64_t bytes = binding.bytes;
        // On a header hit the mapping can be deferred. Resolve it before any device allocation.
        const auto* raw = gguf.tensor_data(*tensor);
        // #12272: lossy BF16 -> Q8_0 is explicit. Source validation uses BF16
        // bytes; placement, MTP, packed dispatch and accounting use Q8_0 bytes.
        std::vector<uint8_t> stripe(convert_bf16 ? bf16_head::stripe_blocks*34 : 0);
        bool bad_values = false;
        auto copy_converted = [&](void* dst, size_t off, size_t n, bool on_host) {
            cudaError_t status = cudaSuccess;
            const bool ok = bf16_head::encode(raw + off/34*64, n/34, stripe.data(), stripe.size(),
                [&](size_t pos, const uint8_t* data, size_t count) {
                    auto* out = static_cast<uint8_t*>(dst)+pos;
                    if (on_host) std::memcpy(out, data, count);
                    else status = cudaMemcpy(out, data, count, cudaMemcpyHostToDevice);
                    return status == cudaSuccess;
                });
            if (ok || status != cudaSuccess) return status;
            bad_values = true;
            return cudaErrorInvalidValue;
        };
        if (convert_bf16)
            std::fprintf(stderr, "strata native head: STRATA_HEAD_BF16_Q8=1: converting BF16 output.weight to Q8_0 (bounded %zu KiB host stripe)\n", stripe.size()/1024);
        void* weights = nullptr;
        void* scratch = nullptr;
        void* scratch_il = nullptr;
        void* host = nullptr;
        int dev0 = -1;
        if (cudaGetDevice(&dev0) != cudaSuccess) { (void) cudaGetLastError(); dev0 = -1; }
        const bool ask_host = env_head_host();
        const bool q6_packed = strata::kernels::native_q6_k_packed_enabled();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        if (env_int_nonzero("STRATA_PEER_HEAD_SPLIT") && peer_device >= 0 && peer_device != dev0 && dev0 >= 0 && !ask_host &&
            !q6_packed && !(effective == 8 && env_nonzero("STRATA_Q8_SM60")) &&
            n_out >= 2 && !env_int_nonzero("STRATA_PEER_NO_P2P")) {
            int p01 = 0, p10 = 0;
            cudaDeviceCanAccessPeer(&p01, dev0, peer_device);
            cudaDeviceCanAccessPeer(&p10, peer_device, dev0);
            if (p01 && p10) {
                cudaError_t e0 = cudaDeviceEnablePeerAccess(peer_device, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
                else if (e0 != cudaSuccess) { (void) cudaGetLastError(); }
                cudaError_t e1 = cudaSuccess;
                {
                    ScopedDev on1(peer_device);
                    e1 = on1.ok() ? cudaDeviceEnablePeerAccess(dev0, 0) : on1.err;
                    if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
                    else if (e1 != cudaSuccess) { (void) cudaGetLastError(); }
                }
                if (e0 == cudaSuccess && e1 == cudaSuccess) {
                    int rows0 = int(n_out/2);
                    const uint64_t row_b = bytes / uint64_t(n_out);
                    const int qcols = (int) strata::kernels::kVerifyMaxT;
                    const int max_st = std::max((int) strata::kernels::kVerifyLongT, qcols);
                    if (kernels::head_screen::enabled(std::getenv("STRATA_PEER_HEAD_CAPACITY"))) {
                        size_t free0=0, free1=0, total=0;
                        bool measured = cudaMemGetInfo(&free0,&total) == cudaSuccess;
                        {
                            ScopedDev on1(peer_device);
                            measured = measured && on1.ok() && cudaMemGetInfo(&free1,&total) == cudaSuccess;
                        }
                        if (measured) {
                            const uint64_t nf = uint64_t(max_st)*kernels::kNonfiniteBlocks*sizeof(uint32_t);
                            const uint64_t fixed0 = kernels::native_q8_1_bytes(int(n_in),kBatchScratchCols) +
                                nf + uint64_t(max_st)*2*(sizeof(float)+sizeof(int32_t));
                            const uint64_t fixed1 = kernels::native_q8_1_bytes(int(n_in),qcols) +
                                kernels::native_q8_1_il_bytes(int(n_in),std::max(4,qcols)) +
                                kernels::argmax_rows_scratch_bytes(max_st) + nf +
                                uint64_t(max_st)*(sizeof(float)+sizeof(int32_t));
                            const int cut = head_capacity_cut(int(n_out),row_b,uint64_t(max_st)*sizeof(float),
                                                              fixed0,fixed1,free0,free1);
                            if (cut) rows0=cut;  // estimates cannot veto the existing allocation attempt
                        } else (void)cudaGetLastError();
                    }
                    const int rows1 = int(n_out)-rows0;
                    const uint64_t bytes0 = uint64_t(rows0)*row_b, bytes1 = uint64_t(rows1)*row_b;
                    bool ok0 = false, ok1 = false;
                    cudaEvent_t ein = nullptr, edone = nullptr;
                    cudaStream_t ps = nullptr;
                    device_ = dev0;
                    peer_device_ = peer_device;
                    ok0 = cudaMalloc(&weights_, bytes0) == cudaSuccess &&
                          cudaMalloc(&scratch_, strata::kernels::native_q8_1_bytes((int) n_in, kBatchScratchCols)) == cudaSuccess &&
                          cudaEventCreateWithFlags(&ein, cudaEventDisableTiming) == cudaSuccess &&
                          cudaMalloc((void**) &max_val0_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &max_idx0_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                          cudaMalloc((void**) &max_val1_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &max_idx1_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                          cudaMalloc((void**) &nf1_, (size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
                    ev_in_ = ein;
                    if (ok0) {
                        ScopedDev on1(peer_device);
                        ok1 = on1.ok() && cudaMalloc(&peer_weights_, bytes1) == cudaSuccess &&
                              cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess &&
                              cudaEventCreateWithFlags(&edone, cudaEventDisableTiming) == cudaSuccess &&
                              cudaMalloc((void**) &peer_xq_, strata::kernels::native_q8_1_bytes((int) n_in, qcols)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_xil_, strata::kernels::native_q8_1_il_bytes((int) n_in, std::max(4, qcols))) == cudaSuccess &&
                              cudaMalloc((void**) &peer_logits_, (size_t) max_st * (size_t) rows1 * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_arg_scratch_, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_max_val_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_max_idx_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_nf_, (size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
                        peer_stream_ = ps;
                        ev_done_ = edone;
                        const size_t peer_arg_bytes = strata::kernels::argmax_rows_scratch_bytes(max_st);
                        if (ok1 && peer_arg_bytes > 0) ok1 = cudaMemset(peer_arg_scratch_, 0, peer_arg_bytes) == cudaSuccess;
                    }
                    if (ok0 && ok1) {
                        if (!convert_bf16) strata::platform::advise_willneed(raw, bytes);
                        ok0 = convert_bf16 ? copy_converted(weights_, 0, bytes0, false) == cudaSuccess : (bytes0 == 0) || cudaMemcpy(weights_, raw, bytes0, cudaMemcpyHostToDevice) == cudaSuccess;
                        if (ok0) {
                            ScopedDev on1(peer_device);
                            ok1 = on1.ok() && (convert_bf16 ? copy_converted(peer_weights_, bytes0, bytes1, false) == cudaSuccess :
                                               cudaMemcpy(peer_weights_, raw+bytes0, bytes1, cudaMemcpyHostToDevice) == cudaSuccess);
                        }
                    }
                    if (ok0 && ok1) {
                        split_rows0_ = rows0;
                        split_rows1_ = rows1;
                        max_split_t_ = max_st;
                        bytes_ = bytes;
                        n_in_ = (int) n_in;
                        n_out_ = (int) n_out;
                        type_ = effective;
                        std::fprintf(stderr,
                                     "strata generate: STRATA_PEER_HEAD_SPLIT=1: split output head (%s) across GPU %d (%d rows, %.1f MiB) "
                                     "and peer GPU %d (%d rows, %.1f MiB) over P2P\n",
                                     strata::ggml_type_name(effective), dev0, rows0, (double) bytes0 / 1048576.0,
                                     peer_device, rows1, (double) bytes1 / 1048576.0);
                        return true;
                    }
                    (void) cudaGetLastError();
                    unload();
                    if (bad_values) { err = "native head: nonrepresentable BF16 output.weight block"; return false; }
                    std::fprintf(stderr, "strata generate: STRATA_PEER_HEAD_SPLIT=1 fell back to single-GPU output head (P2P allocation failed)\n");
                }
            }
        }
#else
        (void) peer_device;
#endif
        // SHORT OF VRAM: the head in mapped pinned host memory. Taken only when the allocation in VRAM fails
        // (or STRATA_HEAD_HOST=1 / STRATA_HEAD_SCREEN_2BIT=1 asks for it); the GEMV kernels read the same pointer either way.
        const bool want_head_screen_2bit = ((int) tensor->type == 14) && (n_in == 2048) &&
                                           strata::kernels::head_screen_2bit_enabled();
        const bool want_q6_inplace = !ask_host && !want_head_screen_2bit && (int) tensor->type == 14 &&
                                     q6_packed &&
                                     strata::kernels::native_q6_k_packed_inplace_enabled();
        const uint64_t pad_bytes = want_q6_inplace ? 1024ULL : 0ULL;
        if (bytes == 0 || bytes > (uint64_t) (std::numeric_limits<size_t>::max)() - pad_bytes) {
            err = "native head: invalid or overflowing weight byte size";
            return false;
        }
        const size_t alloc_bytes = static_cast<size_t>(bytes + pad_bytes);
        cudaError_t status = (ask_host || want_head_screen_2bit) ? cudaErrorMemoryAllocation : cudaMalloc(&weights, alloc_bytes);
        const bool discrete = current_device_spill_allowed();
        if (status != cudaSuccess && (want_head_screen_2bit || (discrete && !env_head_host_off() && !q6_packed))) {
            (void) cudaGetLastError();
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                if (!convert_bf16) strata::platform::advise_willneed(raw, bytes);
                if (!convert_bf16 && bytes > 0) std::memcpy(hp, raw, bytes);
                host = hp;
                weights = dp;
                status = convert_bf16 ? copy_converted(hp, 0, bytes, true) : cudaSuccess;
                if (want_head_screen_2bit) {
                    std::fprintf(stderr, "strata generate: STRATA_HEAD_SCREEN_2BIT=1: exact Q6_K head (%llu MiB) in pinned mapped host memory (0 MiB VRAM)\n",
                                 (unsigned long long) (bytes >> 20));
                } else {
                    std::fprintf(stderr, "strata generate: short of GPU memory: the output head (%llu MiB) stays in pinned host memory and is read over PCIe for every logits row: "
                                         "decode is slower\n", (unsigned long long) (bytes >> 20));
                }
            } else {
                if (hp) cudaFreeHost(hp);
                (void) cudaGetLastError();
            }
        }
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, kBatchScratchCols));
        if (status == cudaSuccess) {
            if (cudaMalloc(&scratch_il, strata::kernels::native_q8_1_il_bytes((int) n_in, kBatchScratchCols)) != cudaSuccess) {
                (void) cudaGetLastError();
                scratch_il = nullptr;
            }
        }
        if (status == cudaSuccess && host == nullptr && bytes > 0 && convert_bf16) {
            status = copy_converted(weights, 0, bytes, false);
        } else if (status == cudaSuccess && host == nullptr && bytes > 0) {
            if (!convert_bf16) strata::platform::advise_willneed(raw, bytes);
            UploadStream up;
            status = cudaMemcpyAsync(weights, raw, bytes, cudaMemcpyHostToDevice, up.s);
            if (status == cudaSuccess) status = up.sync();
        }
        if (status != cudaSuccess) {
            if (host) cudaFreeHost(host);
            weights = host ? nullptr : weights;
            if (scratch_il) cudaFree(scratch_il);
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = bad_values ? "native head: nonrepresentable BF16 output.weight block" : std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        host_ = host;
        device_ = dev0;
        scratch_ = scratch;
        scratch_il_ = scratch_il;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = effective;
        if (want_head_screen_2bit && host_ != nullptr) {
            namespace screen = strata::kernels::head_screen;
            const bool swift = strata::kernels::swift_q6_pack::shape(n_in_, n_out_) &&
                               screen::swift_route(std::getenv("STRATA_SWIFT_SCREEN_ROUTE"), true,
                                   screen::enabled(std::getenv("STRATA_HEAD_SCREEN_WAVE_RESCORE"))) &&
                               swift_head_model(model);
            // Build from the same pinned snapshot as the exact rescore instead of
            // traversing the file mapping for a second time.
            head_screen_2bit_ = strata::kernels::head_screen_2bit_create(host_, weights_, n_in_, n_out_, swift);
        } else if (type_ == 14 && q6_packed) {   // STRATA_Q6_PACKED=1
            if (want_q6_inplace && host_ == nullptr) {
                pending_q6_inplace_ = true;
#if defined(STRATA_USE_HIP)
                const char* selftest = std::getenv("STRATA_Q6P_SELFTEST");
                pending_swift_q6_rows_ = strata::kernels::swift_q6_pack::shape(n_in_, n_out_) &&
                    strata::kernels::head_screen::enabled(std::getenv("STRATA_SWIFT_Q6_PACK_ROWS")) &&
                    !(selftest && (std::strcmp(selftest, "1") == 0 || std::strcmp(selftest, "2") == 0)) && swift_head_model(model);
#endif
            } else {
                packed_bound_ = strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
            }
        }
        if (type_ == 8)   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            packed_bound_ = strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        if (host_ == nullptr && (type_ == 8 || type_ == 14) && strata::kernels::vhead_bitplane_enabled() &&
            !(type_ == 14 && q6_packed)) {
            size_t free_b = 0, total_b = 0;
            // Require >= 1.5 GiB VRAM headroom so small-VRAM / 15360 MiB display-active cards keep their expert slots.
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1536ull << 20)) {
                bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
                if (bitplane_ != nullptr) {
                    std::fprintf(stderr, "strata: exact bit-plane LM head enabled (%s, +%.1f MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)\n",
                                 strata::ggml_type_name((uint32_t) type_),
                                 (double) strata::kernels::vhead_bitplane_bytes(bitplane_) / (1024.0 * 1024.0));
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: what the head holds and where
            namespace mf = strata::core::manifest;
            mf::instance().tensors("head", strata::ggml_type_name((uint32_t) type_), 1, bytes);
            mf::instance().path("head", "output.weight", true,
                                host_ != nullptr ? "held in mapped pinned host memory (short of VRAM or STRATA_HEAD_HOST)" : "held in VRAM",
                                std::string("type ") + strata::ggml_type_name((uint32_t) type_) +
                                    (packed_bound_ ? ", packed storage bound" : pending_q6_inplace_ ? ", packing deferred" : "") +
                                    (bitplane_ != nullptr ? ", bitplane" : "") +
                                    (should_stream_nt() ? ", nt_stream" : "") +
                                    (lm_head_wave32_opt_enabled() ? ", wave32_opt" : ""));
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::finalize_q6_pack(std::string& err, bool dflash2_raw_head) {
    if (!pending_q6_inplace_ || weights_ == nullptr || host_ != nullptr || type_ != 14) return true;
    ScopedDev on0(device_);
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device_) {
        (void) cudaGetLastError();
        err = "native head: unable to select the Q6_K weight device for packing";
        return false;
    }
    pending_q6_inplace_ = false;
    if (pending_swift_q6_rows_) {
        pending_swift_q6_rows_ = false;
        if (dflash2_raw_head) {
            // Serve can gather raw subset rows after this point; generate
            // may already have captured a kernel against the raw view.
            std::fprintf(stderr, "strata native head: Swift Q6_K row-pack unavailable with DFlash2; retaining GGUF rows\n");
            return true;
        }
        using namespace strata::kernels;
        const bool act_cache = head_screen::enabled(std::getenv("STRATA_SWIFT_Q6_PACK_ACT_CACHE"));
        switch (native_swift_q6_pack_rows(weights_, n_in_, n_out_, act_cache)) {
            case SwiftQ6Pack::Ready: packed_bound_ = true; return true;
            case SwiftQ6Pack::Unavailable: break;  // no write; old pack is safe
            case SwiftQ6Pack::Failure:
                // No caller can keep a handle to a partly transformed image.
                unload();
                err = "native head: Swift Q6_K in-place GPU packing failed; refusing to decode";
                return false;
        }
    }
    packed_bound_ = kernels::native_q6_k_pack_in_place(weights_, n_in_, n_out_, "output head");
    if (!packed_bound_) packed_bound_ = kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
    return true;
}

bool NativeHead::to_host(std::string& err) {
    if (is_split() || !weights_ || host_ || packed_bound_ || pending_q6_inplace_ ||
        (type_ == 14 && kernels::native_q6_k_packed_enabled()) ||
        (type_ == 8 && env_nonzero("STRATA_Q8_SM60"))) return false;
    ScopedDev on0(device_);
    if (!on0.ok() || !current_device_spill_allowed()) return false;   // (Q6_K / Q8_0 may be repacked in place: those stay)
    void* hp = nullptr;
    void* dp = nullptr;
    if (cudaHostAlloc(&hp, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head: no pinned host memory for the head";
        return false;
    }
    UploadStream up;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || dp == nullptr ||
        (bytes_ > 0 && (cudaMemcpyAsync(hp, weights_, bytes_, cudaMemcpyDeviceToHost, up.s) != cudaSuccess ||
                        up.sync() != cudaSuccess))) {
        (void) cudaGetLastError();
        cudaFreeHost(hp);
        err = "native head: the head could not be moved to host memory";
        return false;
    }
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; }
    cudaFree(weights_);
    weights_ = dp;
    host_ = hp;
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (is_split()) {
            auto cs0 = static_cast<cudaStream_t>(stream);
            auto ps = static_cast<cudaStream_t>(peer_stream_);
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, cs0);
            ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "native head ev_in");
            {
                ScopedDev on1(peer_device_);
                ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "native head wait ev_in");
                const size_t q8_b = (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1);
                if (q8_b > 0)
                    ck_cuda(cudaMemcpyPeerAsync(peer_xq_, peer_device_, scratch_, device_, q8_b, ps),
                            "native head push q8");
                strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, 1, ps);
                if (split_rows1_ > 0)
                    ck_cuda(cudaMemcpyPeerAsync(logits + split_rows0_, device_, peer_logits_, peer_device_,
                                                (size_t) split_rows1_ * sizeof(float), ps),
                            "native head pull logits");
                ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "native head ev_done");
            }
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, split_rows0_, 1, cs0);
            ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "native head wait ev_done");
            return true;
        }
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::run_batch(const float* mixed, float* logits, int n_tok, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream || n_tok <= 0) {
        err = "native head run_batch requires loaded weights, positive n_tok, device buffers and an explicit stream";
        return false;
    }
    if (n_tok == 1) {
        return run(mixed, logits, stream, err);
    }
    if (is_split()) {
        for (int t = 0; t < n_tok; ++t) {
            if (!run(mixed + (size_t) t * (size_t) n_in_, logits + (size_t) t * (size_t) n_out_, stream, err)) {
                return false;
            }
        }
        return true;
    }
    try {
        const bool wave32_opt = lm_head_wave32_opt_enabled();
        for (int64_t off = 0; off < static_cast<int64_t>(n_tok); off += kBatchScratchCols) {
            const int chunk = static_cast<int>((std::min)(static_cast<int64_t>(kBatchScratchCols), static_cast<int64_t>(n_tok) - off));
            const float* const x_ptr = mixed + (size_t) off * (size_t) n_in_;
            float* const y_ptr = logits + (size_t) off * (size_t) n_out_;
            const bool use_il = wave32_opt && chunk >= 2 && scratch_il_ != nullptr &&
                                strata::kernels::native_mmvq_il_supported(type_, chunk, n_out_);
            if (use_il) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                strata::kernels::native_quantize_q8_1_il(x_ptr, scratch_, scratch_il_, n_in_, chunk, stream);
#else
                strata::kernels::native_quantize_q8_1(x_ptr, scratch_, n_in_, chunk, stream);
                strata::kernels::native_q8_1_interleave(scratch_, scratch_il_, n_in_, chunk, stream);
#endif
                strata::kernels::native_mmvq_il(type_, weights_, scratch_, scratch_il_, y_ptr, n_in_, n_out_, chunk, stream);
            } else if (type_ == 13) {
                strata::kernels::native_q5_k_f32(weights_, x_ptr, scratch_, y_ptr, n_in_, n_out_, chunk, stream);
            } else {
                strata::kernels::native_quantize_q8_1(x_ptr, scratch_, n_in_, chunk, stream);
                strata::kernels::native_mmvq(type_, weights_, scratch_, y_ptr, n_in_, n_out_, chunk, stream);
            }
        }
    } catch (const std::exception& error) {
        err = std::string("native head run_batch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head run_batch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const {
    if (!is_split() || vocab_host == nullptr || n_rows <= 0 || dst == nullptr) {
        err = "native head gather_rows: split head not active or invalid arguments";
        return false;
    }
    const size_t rb = row_bytes();
    if (rb == 0) {
        err = "native head gather_rows: zero row stride";
        return false;
    }
    if ((uint64_t) n_rows > (std::numeric_limits<size_t>::max)() / rb ||
        (uint64_t) n_rows > (std::numeric_limits<size_t>::max)() / sizeof(int32_t)) {
        err = "native head gather_rows: buffer size overflow";
        return false;
    }
    const size_t total_bytes = (size_t) n_rows * rb;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    const bool direct_rows = (dst_dev == device_ || dst_dev == peer_device_) &&
                             kernels::head_screen::enabled(std::getenv("STRATA_PEER_HEAD_DIRECT_ROWS"));
    HeadRowInterval range;
    if (direct_rows &&
        HeadRowInterval::plan(vocab_host, size_t(n_rows), split_rows0_, n_out_, range)) {
        ScopedDev on_dst(dst_dev);
        if (!on_dst.ok()) { err = "native head: cannot select gather destination"; return false; }
        UploadStream up;
        cudaError_t status = cudaSuccess;
        const bool ok = range.submit(split_rows0_, [&](bool peer, size_t first, size_t out, size_t rows) {
            const int owner = peer ? peer_device_ : device_;
            const auto* src = static_cast<const uint8_t*>(peer ? peer_weights_ : weights_)+first*rb;
            status = owner == dst_dev ? cudaMemcpyAsync(dst+out*rb,src,rows*rb,cudaMemcpyDeviceToDevice,up.s)
                                      : cudaMemcpyPeerAsync(dst+out*rb,dst_dev,src,owner,rows*rb,up.s);
            return status == cudaSuccess;
        });
        const auto fence = up.sync();
        if (ok && fence == cudaSuccess) return true;
        err = std::string("native head interval copy: ") + cudaGetErrorString(ok ? fence : status);
        return false; // never replay a partially submitted ordered copy
    }
#else
    constexpr bool direct_rows = false;
#endif
    HeadOwnerRuns runs;
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t id = vocab_host[i];
        if (id < 0 || id >= n_out_) {
            err = "native head gather_rows: vocabulary id out of range";
            return false;
        }
        runs.add(id >= split_rows0_,size_t(i));
    }
    const auto n0 = runs.counts[0], n1 = runs.counts[1];
    const bool scatter0 = !runs.contiguous(false), scatter1 = !runs.contiguous(true);
    const bool direct = direct_rows && !scatter0 && !scatter1;
    std::vector<int32_t> id0, id1;
    std::vector<int64_t> pos0, pos1;
    id0.reserve(n0);
    id1.reserve(n1);
    if (scatter0) pos0.reserve(n0);
    if (scatter1) pos1.reserve(n1);
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t id = vocab_host[i];
        if (id < split_rows0_) {
            id0.push_back(id);
            if (scatter0) pos0.push_back(i);
        } else {
            id1.push_back(id - split_rows0_);
            if (scatter1) pos1.push_back(i);
        }
    }
    std::unique_ptr<uint8_t[]> h_dst, h_tmp;
    if (!direct) h_dst = std::make_unique_for_overwrite<uint8_t[]>(total_bytes);
    const size_t scattered = std::max(scatter0 ? n0 : 0, scatter1 ? n1 : 0);
    if (scattered) h_tmp = std::make_unique_for_overwrite<uint8_t[]>(scattered*rb);
    auto gather_half = [&](int dev, const void* wsrc, const std::vector<int32_t>& ids,
                           const std::vector<int64_t>& pos, size_t first) -> bool {
        if (ids.empty()) return true;
        ScopedDev on_dev(dev);
        if (!on_dev.ok()) { err = "native head: cannot select gather owner"; return false; }
        UploadStream up;
        const size_t bytes = ids.size() * rb;
        if (!direct && bytes > SIZE_MAX-15) { err = "native head: gather size overflow"; return false; }
        const size_t tmp_aligned = direct ? 0 : (bytes + 15u) & ~size_t(15u);
        if (tmp_aligned > SIZE_MAX-ids.size()*sizeof(int32_t)) {
            err = "native head: gather staging overflow"; return false;
        }
        uint8_t* dev_buf = nullptr;
        if (cudaMalloc((void**) &dev_buf, tmp_aligned + ids.size() * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "native head gather_rows: device temporary allocation failed";
            return false;
        }
        // Split setup established bidirectional peer access. An owner may
        // gather into the ordered destination interval without staging its bytes on host.
        uint8_t* const tmp = direct ? dst+first*rb : dev_buf;
        int32_t* const dv = reinterpret_cast<int32_t*>(dev_buf + tmp_aligned);
        uint8_t* const copy_dst = direct ? nullptr : pos.empty() ? h_dst.get()+first*rb : h_tmp.get();
        bool ok = cudaMemcpyAsync(dv, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, up.s) == cudaSuccess;
        if (ok) {
            try {
                kernels::gather_rows(static_cast<const uint8_t*>(wsrc), int64_t(rb), dv, int64_t(ids.size()), tmp, up.s);
                ok = cudaGetLastError() == cudaSuccess;
            } catch (const std::exception& e) {
                // A backend can throw after enqueue. Keep the IDs and any destination
                // staging alive through a real fence, including the default stream.
                (void)cudaStreamSynchronize(up.s);
                (void)cudaFree(dev_buf);
                err = std::string("native head gather: ") + e.what();
                return false;
            }
        }
        const bool ok2 = ok &&
                         (direct || cudaMemcpyAsync(copy_dst, tmp, bytes, cudaMemcpyDeviceToHost, up.s) == cudaSuccess) &&
                         up.sync() == cudaSuccess;
        if (!ok2) (void) up.sync();
        cudaFree(dev_buf);
        if (!ok2) {
            (void) cudaGetLastError();
            err = "native head gather_rows: device gather failed";
            return false;
        }
        if (!pos.empty()) {
            for (size_t k = 0; k < ids.size(); ++k)
                std::memcpy(h_dst.get() + (size_t) pos[k] * rb, h_tmp.get() + k * rb, rb);
        }
        return true;
    };
    if (!gather_half(device_, weights_, id0, pos0, runs.first[0])) return false;
    if (!gather_half(peer_device_, peer_weights_, id1, pos1, runs.first[1])) return false;
    if (direct) return true;
    ScopedDev on_dst(dst_dev);
    if (!on_dst.ok()) { err = "native head: cannot select gather destination"; return false; }
    UploadStream up;
    if (total_bytes > 0 &&
        (cudaMemcpyAsync(dst, h_dst.get(), total_bytes, cudaMemcpyHostToDevice, up.s) != cudaSuccess ||
         up.sync() != cudaSuccess)) {
        (void) cudaGetLastError();
        err = "native head gather_rows: destination upload failed";
        return false;
    }
    return true;
}

void NativeHead::run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                                  void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) const {
    if (!is_split() || !xq || !head_logits_dev0 || !m_out_row || !stream0 ||
        h0 < 0 || HT <= 0 || HT > kernels::kVerifyMaxT || HT > max_split_t_ || h0 > max_split_t_ - HT) {
        throw std::runtime_error("run_verify_split: invalid split head arguments or inactive split head");
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, HT);

    ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split head ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split head peer wait");
        if (q8_bytes > 0)
            ck_cuda(cudaMemcpyAsync(peer_xq_, xq, q8_bytes, cudaMemcpyDefault, ps), "split head peer xq");
        float* const pl = peer_logits_ + (size_t) h0 * (size_t) split_rows1_;
        const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows1_);
        if (il1) {
            if (HT >= 2) strata::kernels::native_q8_1_interleave(peer_xq_, peer_xil_, n_in_, HT, ps);
            strata::kernels::native_mmvq_il(type_, peer_weights_, peer_xq_, peer_xil_, pl, n_in_, split_rows1_, HT, ps);
        } else {
            strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, pl, n_in_, split_rows1_, HT, ps);
        }
        strata::kernels::argmax_rows_val_idx(pl, HT, split_rows1_, split_rows0_, peer_arg_scratch_, peer_max_val_,
                                             peer_max_idx_, ps);
        if (m_nf_row != nullptr)
            strata::kernels::logits_nonfinite_rows(pl, HT, split_rows1_, peer_nf_, ps);
        ck_cuda(cudaMemcpyAsync(max_val1_, peer_max_val_, (size_t) HT * sizeof(float), cudaMemcpyDefault, ps),
                "split head max_val1");
        ck_cuda(cudaMemcpyAsync(max_idx1_, peer_max_idx_, (size_t) HT * sizeof(int32_t), cudaMemcpyDefault, ps),
                "split head max_idx1");
        if (m_nf_row != nullptr)
            ck_cuda(cudaMemcpyAsync(nf1_, peer_nf_, (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t),
                                    cudaMemcpyDefault, ps),
                    "split head nf1");
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split head ev_done");
    }

    float* const hl0 = head_logits_dev0 + (size_t) h0 * (size_t) split_rows0_;
    const bool il0 = use_il && (HT == 1 || xil) && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows0_);
    if (il0) {
        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq, xil, n_in_, HT, cs0);
        strata::kernels::native_mmvq_il(type_, weights_, xq, xil, hl0, n_in_, split_rows0_, HT, cs0);
    } else {
        strata::kernels::native_mmvq(type_, weights_, xq, hl0, n_in_, split_rows0_, HT, cs0);
    }
    strata::kernels::argmax_rows_val_idx(hl0, HT, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::logits_nonfinite_rows(hl0, HT, split_rows0_, m_nf_row, cs0);
    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head join ev_done");
    strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, HT, m_out_row, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
}

bool NativeHead::materialize_logits(float* logits, int T, void* stream0, std::string& err) const {
    if (!is_split() || !peer_logits_ || !logits || T < 1 || T > max_split_t_) {
        err = "native head: invalid split logit materialization";
        return false;
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const VerifySplitLogitsLayout layout{(size_t) split_rows0_, (size_t) split_rows1_};
    if (!layout.valid(T)) { err = "native head: invalid split logit layout"; return false; }
    return layout.merge(T, [&](bool peer, size_t dst, size_t src, size_t n) {
        if (n == 0 || (!peer && dst == src)) return true;
        const cudaError_t e = cudaMemcpyAsync(logits + dst, (peer ? peer_logits_ : logits) + src,
            n * sizeof(float), peer ? cudaMemcpyDefault : cudaMemcpyDeviceToDevice, cs0);
        if (e == cudaSuccess) return true;
        err = std::string("native head split materialization: ") + cudaGetErrorString(e);
        return false;
    });
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
std::atomic<const NativeEmbed*> g_embed{nullptr};
}
void set_native_embed(const NativeEmbed* e) { g_embed.store(e, std::memory_order_release); }
const NativeEmbed* native_embed() { return g_embed.load(std::memory_order_acquire); }

NativeEmbed::~NativeEmbed() {
    ScopedDev on(owner_);
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err,
                       const GgufSplitValidation* prior) {
    if (host_ != nullptr || dev_ != nullptr) {
        err = "native embedding is already loaded";
        return false;
    }
    if (n_embd <= 0 || n_vocab <= 0) {
        err = "native embedding requires positive dimensions";
        return false;
    }
    try {
        const auto model = strata::GgufModel::native_weights(shards, prior);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        if (row_ == 0 || (uint64_t) n_vocab > (std::numeric_limits<uint64_t>::max)() / (uint64_t) row_) {
            err = "native embedding: token_embd.weight byte size overflow";
            row_ = 0;
            bytes_ = 0;
            return false;
        }
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            row_ = 0;
            bytes_ = 0;
            return false;
        }
        if (cudaGetDevice(&owner_) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "native embedding: cannot determine weight owner"; return false;
        }
        const auto* raw = gguf.tensor_data(*t);
        strata::platform::advise_willneed(raw, bytes_);   // copied out of the mapping below
        auto upload_vram = [&](void*& out_dev) -> bool {
            if (bytes_ == 0) return false;
            if (cudaMalloc(&out_dev, bytes_) != cudaSuccess) return false;
            UploadStream up;
            if (cudaMemcpyAsync(out_dev, raw, bytes_, cudaMemcpyHostToDevice, up.s) == cudaSuccess &&
                up.sync() == cudaSuccess) {
                return true;
            }
            (void) cudaFree(out_dev);
            out_dev = nullptr;
            return false;
        };
        // STRATA_EMBED_VRAM=1: place the table in VRAM instead of mapped host memory when >= bytes + 512 MiB free.
        if (env_embed_vram()) {
            size_t free_b = 0, total_b = 0;
            const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            void* d = nullptr;
            constexpr uint64_t kEmbedVramHeadroom = 512ULL << 20;
            if (have_free && (uint64_t) free_b > kEmbedVramHeadroom &&
                (uint64_t) free_b - kEmbedVramHeadroom > bytes_ && upload_vram(d)) {
                std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1: %llu MiB placed in VRAM "
                                     "(%llu MiB were free)\n",
                             (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20));
                dev_ = d;   // host_ stays null: the destructor frees dev_
                type_ = (int) t->type;
                n_embd_ = n_embd;
                n_vocab_ = n_vocab;
                return true;
            }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 not taken (%llu MiB free, the table "
                                 "needs %llu MiB plus 512 MiB): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20));
        }
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            (void) cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (!upload_vram(d)) {
                (void) cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                row_ = 0;
                bytes_ = 0;
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation; fall back cleanly to VRAM.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                (void) cudaGetLastError();
                d = nullptr;
                (void)cudaFreeHost(host_);  // unused: never populate or hold it during VRAM fallback
                host_ = nullptr;
                if (!upload_vram(d)) {
                    (void) cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    row_ = 0;
                    bytes_ = 0;
                    return false;
                }
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                (void) cudaGetLastError();
                (void) cudaFreeHost(host_);
                host_ = nullptr;
                err = "native embedding: no device alias for the mapped table";
                row_ = 0;
                bytes_ = 0;
                return false;
            }
#endif
            if (host_) std::memcpy(host_, raw, bytes_);
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        row_ = 0;
        bytes_ = 0;
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    if (dev_ == nullptr || tokens == nullptr || out == nullptr || n_tok <= 0) return;
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
bool NativeEmbed::swift_residual_ready(int64_t rows) const {
    return dev_ && n_embd_ == strata::prefill::kSwiftEmbedCols && rows > 0 && rows <= strata::prefill::kSwiftEmbedMaxRows &&
           strata::kernels::embed_type_supported(type_) &&
           row_ == strata::kernels::iq_row_bytes(type_, strata::prefill::kSwiftEmbedCols);
}

bool NativeEmbed::swift_token_valid(int64_t id) const {
    return strata::prefill::swift_embed_token(id, n_vocab_);
}

void NativeEmbed::gather_swift_residual(const int32_t* tokens, int64_t rows, float* out, bool dedup, void* stream) const {
    strata::kernels::iq_embed_swift_residual(type_, dev_, row_, tokens, rows, out, dedup, stream);
}
#endif

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    if (dev_ == nullptr || out == nullptr || token < 0 || token >= n_vocab_) return;
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

bool NativeEmbed::copy_row_f32(int64_t token, float* out) const {
    if (out == nullptr || token < 0 || token >= n_vocab_ || n_embd_ <= 0) return false;
    if (host_ != nullptr) {
        const uint8_t* src = static_cast<const uint8_t*>(host_) + (size_t) token * row_;
        if (type_ == 30) {  // BF16
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n_embd_; ++i) {
                uint32_t u = (uint32_t) p[i] << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return true;
        }
        if (type_ == 0) {  // F32
            std::memcpy(out, src, (size_t) n_embd_ * sizeof(float));
            return true;
        }
        if (type_ == 1) {  // F16
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n_embd_; ++i) out[i] = kernels::f32_from_f16(p[i]);
            return true;
        }
    }
    if (dev_ == nullptr) return false;
    ScopedDev on(owner_);   // host lookup may originate on the helper GPU
    if (!on.ok()) return false;
    float* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, (size_t) n_embd_ * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    gather_one(token, tmp, nullptr);
    const cudaError_t ce = cudaMemcpy(out, tmp, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
    (void) cudaFree(tmp);
    return ce == cudaSuccess;
}

}  // namespace strata::core
