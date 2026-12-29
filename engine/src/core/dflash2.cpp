// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"
#include "strata/core/df2_round_profile.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/dflash2_selector_layout.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/platform/host_helpers.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/df2_causal_prefix.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/cpu/swift_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/head_screen_2bit.hpp"
#include "../spec/swift_rdna3_asm_head2bit_w6_gfx1101.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string_view>
#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
cudaError_t df2_stream_sync(cudaStream_t s) { const auto q = cudaStreamQuery(s); return q == cudaErrorNotReady ? cudaStreamSynchronize(s) : q; }
cudaError_t df2_event_sync(cudaEvent_t ev) { const auto q = cudaEventQuery(ev); return q == cudaErrorNotReady ? cudaEventSynchronize(ev) : q; }
template <typename K> cudaError_t df2_memcpy_nz(void* dst, const void* src, size_t n, K k) { return n == 0 ? cudaSuccess : cudaMemcpy(dst, src, n, k); }
template <typename K> cudaError_t df2_memcpy_async_nz(void* dst, const void* src, size_t n, K k, cudaStream_t cs) { return n == 0 ? cudaSuccess : cudaMemcpyAsync(dst, src, n, k, cs); }
cudaError_t df2_memset_nz(void* dst, int v, size_t n) { return n == 0 ? cudaSuccess : cudaMemset(dst, v, n); }
template <typename T> void df2_free_dev(T*& p) { if (p) { (void) cudaFree(p); p = nullptr; } }
template <typename T> void df2_free_host(T*& p) { if (p) { (void) cudaFreeHost(p); p = nullptr; } }
void df2_destroy_event(cudaEvent_t& e) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
void df2_destroy_stream(cudaStream_t& s) { if (s) { (void) cudaStreamDestroy(s); s = nullptr; } }
void df2_publish_meta(int32_t* h, int32_t* d, const int32_t* m, int32_t epoch, cudaStream_t cs) {
    h[18] = epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d, m, 32, cs);
}

bool mapped(size_t bytes, void** h, void** d) {
    *h = nullptr; *d = nullptr;
    if (bytes == 0) return false;
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess || !*h) {
        (void) cudaGetLastError(); *h = nullptr; return false;
    }
    std::memset(*h, 0, bytes);
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess || !*d) {
        (void) cudaFreeHost(*h); (void) cudaGetLastError(); *h = nullptr; *d = nullptr; return false;
    }
    return true;
}

bool fread_full_eintr(void* dst, size_t n, std::FILE* f) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (size_t done = 0; done < n;) {
        errno = 0;
        done += std::fread(out + done, 1, n - done, f);
        if (done == n) return true;
        if (!std::ferror(f) || errno != EINTR) return false;
        std::clearerr(f);
    }
    return true;
}

int df2_env_bit(const char* name) {
    const char* e = std::getenv(name);
    return (e && (e[0] == '0' || e[0] == '1') && e[1] == '\0') ? (e[0] - '0') : -1;
}
bool df2_hip_graph_disabled() {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    return df2_env_bit("STRATA_HIP_GRAPH") != 1;
#else
    return df2_env_bit("STRATA_HIP_GRAPH") == 0;
#endif
}
bool df2_ring_stats_enabled() { return ::strata::platform::env_flag("STRATA_DF2_RING_STATS", false); }
bool df2_env_flag(const char* name, bool default_on) {
    if (default_on) return ::strata::platform::env_bool(name, true);
    const char* e = std::getenv(name);
    return (e && e[0] == '1');
}
bool df2_validate_quant_tensor(int64_t rows, int64_t cols, uint64_t bytes, uint64_t block_bytes, uint64_t& elems) {
    if (rows <= 0 || cols <= 0 || (uint64_t) rows > (std::numeric_limits<uint64_t>::max)() / (uint64_t) cols) return false;
    elems = (uint64_t) rows * (uint64_t) cols;
    return (elems % 32ULL) == 0 && (elems / 32ULL) <= bytes / block_bytes;
}

#ifndef STRATA_DF2_NO_BIND
bool df2_gather_head_rows(const void* hw, int64_t row_bytes, const std::vector<int32_t>& vocab,
                          uint8_t* dst, std::string& err, const char* fail_prefix) {
    int32_t* dv = nullptr;
    if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess) { err = "dflash2: the draft vocabulary's head rows do not fit"; return false; }
    const cudaError_t ce1 = df2_memcpy_nz(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
    if (ce1 == cudaSuccess) kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dst, nullptr);
    const cudaError_t ce2 = (ce1 == cudaSuccess) ? df2_stream_sync(nullptr) : ce1;
    (void) cudaFree(dv);
    if (ce2 != cudaSuccess) { err = std::string(fail_prefix) + cudaGetErrorString(ce2); return false; }
    return true;
}
#endif

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
#if defined(__linux__)
    if (cuda_handle_ != nullptr && cuda_close_ != nullptr) {
        if (cuda_get_stats_ != nullptr) {
            StrataDf2CudaStats st{};
            if (cuda_get_stats_(cuda_handle_, &st) && st.draft_calls > 0) {
                std::fprintf(stderr, "strata dflash2 cuda [%s]: %llu drafts (avg %.3f ms/r), %llu ctx rows (%.1f ms), %.1f MiB NV VRAM (0 MiB AMD VRAM)\n",
                             st.device_name, (unsigned long long) st.draft_calls,
                             st.draft_total_ms / (double) st.draft_calls,
                             (unsigned long long) st.ctx_rows, st.ctx_total_ms,
                             (double) st.vram_bytes / 1048576.0);
            }
        }
        cuda_close_(cuda_handle_);
        cuda_handle_ = nullptr;
    }
    if (cuda_copy_cs_) {
        const OnDevice on_d(device_ >= 0 ? device_ : 0);
        (void) df2_stream_sync(cuda_copy_cs_);
        df2_destroy_stream(cuda_copy_cs_);
    }
    if (cuda_hip_taps_pin_) {
        const OnDevice on_d(device_ >= 0 ? device_ : 0);
        df2_free_host(cuda_hip_taps_pin_);
    }
    if (cuda_dl_ != nullptr) {
        ::dlclose(cuda_dl_);
        cuda_dl_ = nullptr;
    }
#endif
    if (device_ < 0) return;
    if (prefix_probe_ && prefix_completed_ && prefix_drafts_ > 0) {
        std::fprintf(stderr, "strata dflash2: causal prefix mode=%d physical=8 active=%d drafts=%d layers=1 completed=%llu ineligible=%llu digest=%016llx\n",
                     prefix_mode_, prefix_drafts_ + 1, prefix_drafts_, (unsigned long long) prefix_completed_,
                     (unsigned long long) prefix_ineligible_, (unsigned long long) prefix_digest_);
    }
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) (void) df2_stream_sync(cs_);
    if (cs2_) (void) df2_stream_sync(cs2_);
    for (cudaGraphExec_t& e : exec_)
        if (e) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    df2_free_host(h_logq_); df2_free_host(h_logd_); df2_free_host(dpend_); df2_free_host(h_meta_); df2_free_host(h_out_);
    df2_free_dev(rb_q_); df2_free_dev(rb_d_); df2_free_dev(rb_pos_);
    if (!blob_shared_) df2_free_dev(blob_);
    df2_free_dev(landing_); df2_free_dev(tag_); df2_free_dev(d_meta_);
    df2_free_dev(xq_); df2_free_dev(xil_); df2_free_dev(xqp_); df2_free_dev(xdp_);
    df2_free_dev(xqc_); df2_free_dev(xdc_); df2_free_dev(rt_ctx_); df2_free_dev(rope_inv_);
    for (int l = 0; l < 8; ++l) { df2_free_dev(kring_[l]); df2_free_dev(vring_[l]); }
    df2_free_dev(fcy_); df2_free_dev(kc_); df2_free_dev(vc_); df2_free_dev(h_); df2_free_dev(xn_); df2_free_dev(dyn_);
    df2_free_dev(q_); df2_free_dev(qn_); df2_free_dev(k_); df2_free_dev(v_); df2_free_dev(kblk_); df2_free_dev(o_);
    df2_free_dev(gate_); df2_free_dev(up_); df2_free_dev(mlp_); df2_free_dev(part_); df2_free_dev(fn_);
    df2_free_dev(logits_); df2_free_dev(topval_); df2_free_dev(hsel_); df2_free_dev(toptok_); df2_free_dev(topscratch_);
    if (head_screen_) { kernels::head_screen_2bit_destroy(head_screen_); head_screen_ = nullptr; }
    if (!dhead_shared_ && !blob_shared_) { df2_free_dev(dvocab_); df2_free_dev(dhead_); }
    df2_destroy_stream(cs_); df2_destroy_stream(cs2_);
    df2_destroy_event(ev_fork_); df2_destroy_event(ev_join_); df2_destroy_event(ev_a_); df2_destroy_event(ev_b_);
    for (cudaEvent_t& e : ev_ctx_) df2_destroy_event(e);
    for (cudaEvent_t& e : ev_hs_) df2_destroy_event(e);
    free_ctx_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;

    bool batch_ready = false;
    int32_t* pos = nullptr;
    uint8_t* xqc = nullptr;
    float *rt = nullptr, *xdc = nullptr, *deferred_landing = nullptr, *fcy = nullptr, *kc = nullptr, *vc = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};

    struct MatDesc { const void* w = nullptr; int rows = 0, cols = 0; bool q4 = false; };
    struct LayerPtrs {
        const float *input_layernorm = nullptr, *post_attention_layernorm = nullptr, *base_a = nullptr, *base_m = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        MatDesc akp, mkp, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    };
    bool ptrs_ready = false, sel_pred_q4 = false;
    LayerPtrs layers[8];
    MatDesc fc, sel_hidden_proj;
    const float *hidden_norm = nullptr, *final_norm = nullptr;
    const uint16_t *sel_pred_cb = nullptr, *sel_succ_cb = nullptr;

    int8_t* rb_hq = nullptr;
    float* rb_hd = nullptr;
    int32_t* rb_hpos = nullptr;
    size_t rb_hcap = 0;
    std::vector<int32_t> rb_pos_scratch;

    static bool dispatch_gemm(const kernels::Df2Mat* mats, int nmats, int cols, int ncols, cudaStream_t cs,
                              const uint8_t* xq, const float* xd, bool grid) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (grid && kernels::df2_swift_context_grid(mats, nmats, xq, xd, cols, ncols, cs)) return true;
#else
        (void) grid;
#endif
        kernels::df2_gemm(mats, nmats, xq, xd, cols, ncols, cs);
        return false;
    }
    static bool gemm1(const MatDesc& m0, float* o0, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool grid = false) {
        const kernels::Df2Mat mats[1] = {{m0.w, o0, m0.rows, m0.q4}};
        return dispatch_gemm(mats, 1, m0.cols, ncols, cs, xq, xd, grid);
    }
    static bool gemm2(const MatDesc& m0, const MatDesc& m1, float* o0, float* o1, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool grid = false) {
        const kernels::Df2Mat mats[2] = {{m0.w, o0, m0.rows, m0.q4}, {m1.w, o1, m1.rows, m1.q4}};
        return dispatch_gemm(mats, 2, m0.cols, ncols, cs, xq, xd, grid);
    }
    static void gemm3(const MatDesc& m0, const MatDesc& m1, const MatDesc& m2, float* o0, float* o1, float* o2, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd) {
        const kernels::Df2Mat mats[3] = {{m0.w, o0, m0.rows, m0.q4}, {m1.w, o1, m1.rows, m1.q4}, {m2.w, o2, m2.rows, m2.q4}};
        kernels::df2_gemm(mats, 3, xq, xd, m0.cols, ncols, cs);
    }

    static CtxBatch* ensure_ptrs(CtxBatch*& slot, const Dflash2Drafter& d, std::string& err) {
        if (!slot) slot = new CtxBatch();
        if (!slot->ptrs_ready && !slot->resolve(d, err)) return nullptr;
        return slot;
    }

    static bool is_swift_q4_lite(const Dflash2Drafter& d) {
        return std::string_view(kGeometryName) == "q4_lite" && d.N_ == 2048 && d.NKV_ == 2 && d.NH_ == 16 &&
               d.L_ == 5 && d.HD_ == 128 && d.I_ == 6144 && d.taps_.size() == 5 && d.vocab_ == 248320;
    }

    bool resolve(const Dflash2Drafter& d, std::string& err) {
        auto make_mat = [&](const std::string& name) -> MatDesc {
            const Tensor& t = d.find(name);
            return MatDesc{d.blob_ + t.off, (int) t.rows, (int) t.cols, t.dtype == "q4_0"};
        };
        try {
            fc = make_mat("fc.weight");
            hidden_norm = d.f32("hidden_norm.weight");
            final_norm = d.f32("norm.weight");
            sel_hidden_proj = make_mat("candidate_selector.hidden_projection.weight");
            const Tensor& pred_t = d.find("candidate_selector.predecessor_codebook");
            const Tensor& succ_t = d.find("candidate_selector.successor_codebook");
            sel_pred_cb = reinterpret_cast<const uint16_t*>(d.blob_ + pred_t.off);
            sel_succ_cb = reinterpret_cast<const uint16_t*>(d.blob_ + succ_t.off);
            // load() validates both layouts before allocation; clones copy the validated index.
            sel_pred_q4 = (pred_t.dtype == "q4_0");
            for (int l = 0; l < d.L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                LayerPtrs& lp = layers[l];
                lp.input_layernorm = d.f32(p + "input_layernorm.weight");
                lp.post_attention_layernorm = d.f32(p + "post_attention_layernorm.weight");
                lp.base_a = d.f32(p + "attention_conv.base_kernel");
                lp.base_m = d.f32(p + "mlp_conv.base_kernel");
                lp.q_norm = d.f32(p + "self_attn.q_norm.weight");
                lp.k_norm = d.f32(p + "self_attn.k_norm.weight");
                lp.akp = make_mat(p + "attention_conv.kernel_projection.weight");
                lp.mkp = make_mat(p + "mlp_conv.kernel_projection.weight");
                lp.q_proj = make_mat(p + "self_attn.q_proj.weight");
                lp.k_proj = make_mat(p + "self_attn.k_proj.weight");
                lp.v_proj = make_mat(p + "self_attn.v_proj.weight");
                lp.o_proj = make_mat(p + "self_attn.o_proj.weight");
                lp.gate_proj = make_mat(p + "mlp.gate_proj.weight");
                lp.up_proj = make_mat(p + "mlp.up_proj.weight");
                lp.down_proj = make_mat(p + "mlp.down_proj.weight");
            }
            ptrs_ready = true;
        } catch (const std::exception& e) {
            err = e.what();
            ptrs_ready = false;
            return false;
        }
        return true;
    }

    void free_batch_gpu() {
        df2_free_dev(pos); df2_free_dev(rt); df2_free_dev(xqc); df2_free_dev(xdc);
        df2_free_dev(fcy); df2_free_dev(kc); df2_free_dev(vc); df2_free_dev(deferred_landing);
        for (int i = 0; i < 2; ++i) { df2_free_host(h_logq[i]); df2_free_host(h_logd[i]); df2_destroy_event(ev[i]); }
        batch_ready = false;
    }
    void free_rb_host() { df2_free_host(rb_hq); df2_free_host(rb_hd); df2_free_host(rb_hpos); rb_hcap = 0; }

    bool ensure_rb_host(size_t need_rows, size_t n_b, size_t nb32, std::string& err) {
        if (rb_hq != nullptr && rb_hd != nullptr && rb_hpos != nullptr && rb_hcap >= need_rows) return true;
        constexpr size_t kMaxSz = (std::numeric_limits<size_t>::max)();
        if (need_rows == 0 || (n_b > 0 && need_rows > kMaxSz / n_b) ||
            (nb32 > 0 && need_rows > kMaxSz / (nb32 * sizeof(float))) ||
            need_rows > kMaxSz / sizeof(int32_t)) {
            err = "dflash2: ring rebuild host staging size overflow";
            return false;
        }
        free_rb_host();
        if (cudaHostAlloc((void**) &rb_hq, need_rows * n_b, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &rb_hd, need_rows * nb32 * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &rb_hpos, need_rows * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            free_rb_host();
            (void) cudaGetLastError();
            err = "dflash2: the ring rebuild's pinned host staging does not fit";
            return false;
        }
        rb_hcap = need_rows;
        return true;
    }
};

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    cb->free_batch_gpu();
    cb->free_rb_host();
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (!ctx_batch_) ctx_batch_ = new CtxBatch();
    auto* cb = ctx_batch_;
    if (cb->batch_ready) return true;
    constexpr int B = CtxBatch::kB;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
    };
    const size_t tap_n = std::max<size_t>(taps_.size(), 1) * (size_t) N_;
    bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
              dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
              dev(&cb->fcy, (size_t) B * N_) && dev(&cb->kc, (size_t) B * NKV_ * HD_) &&
              dev(&cb->vc, (size_t) B * NKV_ * HD_);
    for (int i = 0; ok && log_on_ && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * N_, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        cb->free_batch_gpu();
        (void) err;
        return false;
    }
    cb->batch_ready = true;
    return true;
}

// STRATA_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof : Df2RoundProfile<cudaEvent_t> {};

void Dflash2Drafter::prof_free() {
    if (prof_ != nullptr) {
        if (device_ >= 0) {
            const OnDevice on_device(device_);
            for (cudaEvent_t& e : prof_->events) df2_destroy_event(e);
        }
        delete prof_;
        prof_ = nullptr;
    }
}

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    const char* e = std::getenv("STRATA_DF2_SKIP");
    return e != nullptr && e[0] != '\0' && std::strstr(e, what) != nullptr;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    prof_->stamp(name, [](cudaEvent_t& e) {
        if (cudaEventCreate(&e) == cudaSuccess) return true;
        e = nullptr;
        (void) cudaGetLastError();
        return false;
    }, [this](cudaEvent_t e) {
        if (cudaEventRecord(e, cs_) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    });
}

void Dflash2Drafter::prof_collect() {
    prof_->harvest([](cudaEvent_t a, cudaEvent_t b, float& ms) {
        return cudaEventElapsedTime(&ms, a, b) == cudaSuccess;
    });
}

void Dflash2Drafter::prof_report() const {
    if (!prof_) return;
    if (prof_->dropped)
        std::fprintf(stderr, "strata dflash2 profile: discarded %lld incomplete rounds\n", (long long) prof_->dropped);
    if (prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "strata dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.data(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err,
                         const PackAdmission& admit) {
    pack_tap_.clear();
    pack_source_.clear();
    device_ = device;
#if defined(__linux__)
    if (df2_env_flag("STRATA_DFLASH2_CUDA", false)) {
        std::vector<std::string> candidates;
        if (const char* lib_env = std::getenv("STRATA_DF2_CUDA_LIB"); lib_env && lib_env[0]) {
            candidates.emplace_back(lib_env);
        }
        char exe_buf[4096] = {};
        const ssize_t exe_n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (exe_n > 0) {
            exe_buf[exe_n] = '\0';
            std::string exe_dir(exe_buf);
            const size_t slash = exe_dir.find_last_of('/');
            if (slash != std::string::npos) {
                exe_dir.resize(slash);
                candidates.push_back(exe_dir + "/libstrata_cuda_dflash2_sm86.so");
                candidates.push_back(exe_dir + "/../build-kfd-native/libstrata_cuda_dflash2_sm86.so");
            }
        }
        candidates.emplace_back("./build-kfd-native/libstrata_cuda_dflash2_sm86.so");
        candidates.emplace_back("libstrata_cuda_dflash2_sm86.so");

        void* dl = nullptr;
        std::string last_dl_err;
        for (const auto& c : candidates) {
            dl = ::dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (dl) break;
            if (const char* e = ::dlerror()) last_dl_err = e;
        }
        if (!dl) {
            err = "dflash2: STRATA_DFLASH2_CUDA=1 could not load libstrata_cuda_dflash2_sm86.so (" + last_dl_err + ")";
            return false;
        }
        auto fn_open = reinterpret_cast<decltype(&strata_df2_cuda_open)>(::dlsym(dl, "strata_df2_cuda_open"));
        cuda_bind_head_       = reinterpret_cast<decltype(&strata_df2_cuda_bind_head)>(::dlsym(dl, "strata_df2_cuda_bind_head"));
        cuda_set_max_drafts_  = reinterpret_cast<decltype(&strata_df2_cuda_set_max_drafts)>(::dlsym(dl, "strata_df2_cuda_set_max_drafts"));
        cuda_context_         = reinterpret_cast<decltype(&strata_df2_cuda_context)>(::dlsym(dl, "strata_df2_cuda_context"));
        cuda_draft_launch_    = reinterpret_cast<decltype(&strata_df2_cuda_draft_launch)>(::dlsym(dl, "strata_df2_cuda_draft_launch"));
        cuda_draft_finish_    = reinterpret_cast<decltype(&strata_df2_cuda_draft_finish)>(::dlsym(dl, "strata_df2_cuda_draft_finish"));
        cuda_invalidate_ring_ = reinterpret_cast<decltype(&strata_df2_cuda_invalidate_ring)>(::dlsym(dl, "strata_df2_cuda_invalidate_ring"));
        cuda_get_stats_       = reinterpret_cast<decltype(&strata_df2_cuda_get_stats)>(::dlsym(dl, "strata_df2_cuda_get_stats"));
        cuda_close_           = reinterpret_cast<decltype(&strata_df2_cuda_close)>(::dlsym(dl, "strata_df2_cuda_close"));
        cuda_dl_ = dl;
        if (!fn_open || !cuda_bind_head_ || !cuda_set_max_drafts_ || !cuda_context_ ||
            !cuda_draft_launch_ || !cuda_draft_finish_ || !cuda_invalidate_ring_ || !cuda_get_stats_ || !cuda_close_) {
            err = "dflash2: libstrata_cuda_dflash2_sm86.so missing required symbols";
            return false;
        }

        int32_t cuda_dev = 0;
        if (const char* d_env = std::getenv("STRATA_DF2_CUDA_DEVICE"); d_env && d_env[0]) {
            cuda_dev = std::atoi(d_env);
        }
        const char* mode_env = std::getenv("STRATA_DF2_ATTN_MODE");
        const bool causal = dflash2_causal_attention(mode_env ? mode_env : "", kGeometryName);

        StrataDf2CudaConfig cfg{};
        cfg.df2p_path = path.c_str();
        cfg.device_id = cuda_dev;
        cfg.max_drafts = ndraft_;
        cfg.enable_fork = df2_env_flag("STRATA_DF2_CUDA_FORK", true) ? 1 : 0;
        cfg.enable_causal = causal ? 1 : 0;

        StrataDf2CudaInfo info{};
        char cerr[512] = {};
        void* ch = fn_open(&cfg, &info, cerr, sizeof(cerr));
        if (!ch) {
            err = cerr[0] ? std::string(cerr) : "dflash2: strata_df2_cuda_open failed";
            return false;
        }
        cuda_handle_ = ch;
        N_ = info.N; L_ = info.L; NH_ = info.NH; NKV_ = info.NKV; HD_ = info.HD; I_ = info.I;
        window_ = info.window; group_ = info.group; rank_ = info.rank; mask_token_ = info.mask_token;
        vocab_ = info.vocab; theta_ = info.theta; eps_ = info.eps; q4_ = (info.is_q4 != 0);
        pack_tap_ = info.pack_tap; pack_source_ = info.pack_source;
        taps_.assign(info.taps, info.taps + info.n_taps);
        cuda_nv_vram_ = info.vram_bytes;
        vram_ = 0;  // 0 B allocated on AMD RX 7800 XT!

        if (admit && !admit(*this, err)) {
            cuda_close_(cuda_handle_);
            cuda_handle_ = nullptr;
            return false;
        }

        const OnDevice on_d(device_);
        if (cudaStreamCreateWithFlags(&cuda_copy_cs_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaHostAlloc((void**) &cuda_hip_taps_pin_, (size_t) kRows * taps_.size() * (size_t) N_ * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "dflash2: failed allocating HIP tap transfer buffer for CUDA offload";
            return false;
        }
        cuda_emb_tmp_.resize((size_t) N_, 0.0f);
        std::fprintf(stderr, "strata dflash2: CUDA offload opened [%s] %s (0.0 MiB AMD VRAM, %.1f MiB NV VRAM)\n",
                     info.device_name, q4_ ? "Q4_0" : "Q8_0", (double) cuda_nv_vram_ / 1048576.0);
        return true;
    }
#endif
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (!fread_full_eintr(hdr, sizeof(hdr), f) || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    if (hdr[2] == 0 || hdr[2] > (64u << 20)) { err = "dflash2: invalid pack index size"; return false; }
    std::string index(hdr[2], ' ');
    if (!fread_full_eintr(index.data(), hdr[2], f)) { err = "dflash2: the pack's index is cut short"; return false; }
    const uint64_t data_off = 12ULL + (uint64_t) hdr[2];
    uint64_t total = 0;
    std::string line;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        line.assign(index, i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string_view key(b);
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "tap") pack_tap_ = c;
            else if (key == "source") pack_source_ = c;
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 < 0 || v2 < 0 || v3 < 0 || v4 < 0) {
                err = "dflash2: negative tensor metadata in pack index";
                return false;
            }
            const uint64_t uoff = (uint64_t) v3, ubytes = (uint64_t) v4;
            if (uoff > (std::numeric_limits<uint64_t>::max)() - ubytes) {
                err = "dflash2: tensor offset/size overflow in pack index";
                return false;
            }
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = uoff; t.bytes = ubytes;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    const bool shape_flash_next = (NH_ == 32 && NKV_ == 8 && N_ == 2560);
    const bool shape_qwen4      = (NH_ == 16 && NKV_ == 2 && N_ == 2048);
    if (tensors_.empty() || (!shape_flash_next && !shape_qwen4) || HD_ != 128 || rank_ != 256 ||
        L_ <= 0 || L_ > 8 || group_ <= 0 || (N_ % group_ != 0) || I_ <= 0 || window_ < 0 || window_ + 16 > kRing ||
        !std::isfinite(theta_) || theta_ <= 0.0f || !std::isfinite(eps_) || eps_ <= 0.0f) {
        err = "dflash2: the pack's shape is not a supported drafter (expected Flash-Next 32/8/2560 or Qwen4 16/2/2048)";
        return false;
    }
    // select_kernel uses one layout flag for both row strides and decoders.
    // Refuse mixed or unsupported books before uploading or tiling any weight.
    try {
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if (!dflash2_selector_codebooks_compatible(pred.dtype, succ.dtype)) {
            err = "dflash2: selector codebooks must both be BF16 or both be Q4_0";
            return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    // Reject a target/tap mismatch before allocating any VRAM; the MTP fallback
    // must retain its allocation budget when DFlash2 is not usable.
    if (admit && !admit(*this, err)) return false;
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (max_bytes > 0 && cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { if (p) (void) cudaFree(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
        if (t.off > (std::numeric_limits<uint64_t>::max)() - data_off) {
            err = "dflash2: tensor file offset overflow";
            return false;
        }
        const uint64_t file_off = data_off + t.off;
#if defined(_WIN32)
        if (file_off > (uint64_t) (std::numeric_limits<long long>::max)() ||
            _fseeki64(f, (long long) file_off, SEEK_SET) != 0) { err = "dflash2: pack seek failed"; return false; }
#else
        if (file_off > (uint64_t) (std::numeric_limits<off_t>::max)() ||
            fseeko(f, (off_t) file_off, SEEK_SET) != 0) { err = "dflash2: pack seek failed"; return false; }
#endif
        if (t.bytes > 0 && !fread_full_eintr(stage.data(), (size_t) t.bytes, f)) { err = "dflash2: the pack is shorter than its index"; return false; }
        const bool is_q8 = (t.dtype == "q8_0");
        const bool is_q4_tiled = (t.dtype == "q4_0" && t.name.find("_codebook") == std::string::npos);
        if (is_q8 || is_q4_tiled) {
            // GGUF/GGML blocks -> tiled qs/nibble plane at tensor offset, then d plane (same total bytes)
            uint64_t elems = 0;
            if (!df2_validate_quant_tensor(t.rows, t.cols, t.bytes, is_q8 ? 34ULL : 18ULL, elems)) {
                err = is_q8 ? "dflash2: invalid q8_0 tensor dimensions" : "dflash2: invalid q4_0 tensor dimensions";
                return false;
            }
            if (df2_memcpy_nz(tmp, stage.data(), (size_t) t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: weight upload failed";
                return false;
            }
            if (is_q8)
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + elems, (int) t.cols, (int64_t) (elems / 32ULL), nullptr);
            else {
                kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + elems / 2ULL, (int) t.cols, (int64_t) (elems / 32ULL), nullptr);
                q4_ = true;
            }
            if (df2_stream_sync(nullptr) != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
        } else if (df2_memcpy_nz(blob_ + t.off, stage.data(), (size_t) t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    if (!CtxBatch::ensure_ptrs(ctx_batch_, *this, err)) return false;
    if (!make_streams(err)) return false;
    return alloc(err);
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with STRATA_DF2_PRIO=1, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP)
    const bool hi_prio = df2_env_flag("STRATA_DF2_PRIO", false);
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    stream_priority_ = hi_prio ? prio_hi : 0;
    const auto status = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, stream_priority_);
#else
    const bool hi_prio = df2_env_flag("STRATA_DF2_PRIO", true);
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    stream_priority_ = hi_prio ? prio_hi : 0;
    const auto status = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, stream_priority_);
#endif
    if (status != cudaSuccess) { err = "dflash2: stream"; return false; }
    if (df2_env_flag("STRATA_DF2_PROFILE", false)) prof_ = new Prof();
    if (df2_env_flag("STRATA_DF2_TIMING", false)) {
        if (cudaEventCreate(&ev_a_) == cudaSuccess && cudaEventCreate(&ev_b_) == cudaSuccess) {
            timing_ = true;
        } else {
            df2_destroy_event(ev_a_);
            df2_destroy_event(ev_b_);
            (void) cudaGetLastError();
        }
    }
    return true;
}

// No additional stream or synchronization objects on the default single-
// stream path. Allocate before the first forked capture (never inside it).
// On a partial failure, the destructor owns every successfully made handle;
// a retry fills only missing ones and cannot record a half-initialized fork.
bool Dflash2Drafter::ensure_fork_stream(std::string& err) {
    if (!cs2_) {
#if defined(STRATA_USE_HIP)
        const auto status = hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, stream_priority_);
#else
        const auto status = cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, stream_priority_);
#endif
        if (status != cudaSuccess || !cs2_) { cs2_ = nullptr; err = "dflash2: fork stream"; return false; }
    }
    auto ensure = [&](cudaEvent_t& e) {
        if (e) return true;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess && e) return true;
        e = nullptr;
        err = "dflash2: fork events";
        return false;
    };
    if (!ensure(ev_fork_) || !ensure(ev_join_) || !ensure(ev_hs_[0]) || !ensure(ev_hs_[1])) return false;
    for (int l = 0; l < L_; ++l)
        if (!ensure(ev_ctx_[l])) return false;
    return true;
}

bool Dflash2Drafter::swift_context_grid_enabled() const {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_DF2_NO_BIND)
    // An unbound pack is used by dflash2_ring_test. Reject bind_raw
    // callbacks and non-native embeddings in the actual inference path.
    return context_grid_mode_ == 1 && !prof_ && (!bound_ || (standard_embed_ && native_embed()));
#else
    return false;
#endif
}

bool Dflash2Drafter::alloc(std::string& err) {
    if (!CtxBatch::ensure_ptrs(ctx_batch_, *this, err)) return false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int warm_bit = df2_env_bit("STRATA_DF2_WARM_CAP");
    const int mask_bit = df2_env_bit("STRATA_DF2_MASK_REUSE");
    const int reuse_bit = df2_env_bit("STRATA_DF2_SELECTOR_REUSE");
    const int topk_bit = df2_env_bit("STRATA_DF2_TOPK_LANE_WINNERS");
    const int prefix_bit = df2_env_bit("STRATA_DF2_CAUSAL_PREFIX");
    const int tail_bit = df2_env_bit("STRATA_DF2_CONTEXT_TAIL");
    const bool swift_batch = CtxBatch::is_swift_q4_lite(*this) &&
        !::strata::platform::env_flag("STRATA_DF2_SKIP", false) &&
        !::strata::platform::env_flag("STRATA_DF2_DUMP", false) &&
        !::strata::platform::env_flag("STRATA_DF2_GEMM", false) &&
        !::strata::platform::env_flag("STRATA_DF2_GEMM4", false);
    const int grid_bit = swift_batch ? df2_env_bit("STRATA_DF2_CONTEXT_GRID") : -1;
    const int replay_bit = swift_batch ? df2_env_bit("STRATA_DF2_CATCHUP_64") : -1;
    const int final_bit = (swift_batch && group_ == 16) ? df2_env_bit("STRATA_DF2_FINAL_WRITES") : -1;
    const bool observe = df2_env_bit("STRATA_AB_DECODE_PROBE") == 1;
    probe_selector_ = observe && reuse_bit >= 0;
    if ((warm_bit >= 0 || mask_bit >= 0 || reuse_bit == 1 || topk_bit >= 0 || prefix_bit >= 0 ||
         tail_bit >= 0 || grid_bit >= 0 || replay_bit >= 0 || final_bit >= 0) && N_ == 2048) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, device_) != hipSuccess) (void) hipGetLastError();
        else if (p.warpSize == 32 && kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) {
            warm_mode_ = warm_bit;
            mask_mode_ = mask_bit;
            mask_probe_ = mask_bit >= 0 && observe;
            reuse_selector_ = (reuse_bit == 1);
            topk_lane_winners_ = (topk_bit == 1);
            topk_probe_ = topk_bit >= 0 && observe;
            prefix_mode_ = prefix_bit;
            prefix_probe_ = prefix_bit >= 0 && observe;
            context_tail_mode_ = tail_bit;
            context_tail_probe_ = tail_bit >= 0 && observe;
            context_grid_mode_ = grid_bit;
            context_grid_probe_ = grid_bit >= 0 && observe;
            deferred_batch_mode_ = replay_bit;
            deferred_batch_probe_ = replay_bit >= 0 && observe;
            final_writes_mode_ = final_bit;
            final_writes_probe_ = final_bit >= 0 && observe;
        }
    }
#endif
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    bool ok = dev(&d_meta_, 32) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xil_, kernels::native_q8_1_il_bytes(N_, kRows) + 4096) && dev(&xqp_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdp_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&xqc_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdc_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&dyn_, B * 640) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, (size_t) kernels::kDf2MaxChunks * 8 * 32 * 130) && dev(&fn_, B * N_) && dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    ok = ok && dev(&landing_, (size_t) kRows * std::max<size_t>(taps_.size(), 1) * (size_t) N_);
    for (int l = 0; ok && l < L_; ++l) ok = dev(&kring_[l], (size_t) kRing * NKV_ * HD_) && dev(&vring_[l], (size_t) kRing * NKV_ * HD_);
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    rt_blk_ = rt_ctx_ + B * 128;
    df2_memset_nz(rt_ctx_, 0, 2 * B * 128 * 4);
    kernels::df2_rope_inv(theta_, rope_inv_, nullptr);
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    df2_memset_nz(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    const size_t xp_bytes = (size_t) 5 * N_ * 8 + 4096;
    const size_t xd_bytes = ((size_t) 5 * N_ / 32 * 8 + 64) * 4;
    df2_memset_nz(xqp_, 0, xp_bytes);
    df2_memset_nz(xdp_, 0, xd_bytes);
    df2_memset_nz(xqc_, 0, xp_bytes);
    df2_memset_nz(xdc_, 0, xd_bytes);
    const size_t ring_bytes = (size_t) kRing * NKV_ * HD_ * 4;
    for (int l = 0; l < L_; ++l) { df2_memset_nz(kring_[l], 0, ring_bytes); df2_memset_nz(vring_[l], 0, ring_bytes); }
    return df2_stream_sync(nullptr) == cudaSuccess;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    standard_embed_ = false;  // bind_raw can provide a position-dependent embedding callback
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty() && !dvocab_) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (vocab.size() > (std::numeric_limits<size_t>::max)() / 4) { err = "dflash2: draft vocabulary size overflow"; return false; }
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
            if (df2_memcpy_nz(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                df2_free_dev(dvocab_);
                err = "dflash2: draft vocabulary upload failed";
                return false;
            }
            vram_ += vocab.size() * 4;
        }
    }
    if (!head_screen_) {
        if (n_dvocab_ <= 0 || n_dvocab_ > 4096LL * kernels::kDf2TopBlocks) { err = "dflash2: the head has too many rows for the top-k"; return false; }
        if ((uint64_t) n_dvocab_ > (std::numeric_limits<size_t>::max)() / ((uint64_t) kDrafts * 4ULL)) { err = "dflash2: draft logits size overflow"; return false; }
        if (!logits_) {
            if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
            vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        }
    }
    bound_ = true;
    return true;
}

#ifndef STRATA_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with the peer API
bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
#if defined(__linux__)
    if (cuda_handle_ != nullptr) {
        const OnDevice on_device(device_);
        if (head == nullptr || !head->loaded()) { err = "dflash2: CUDA offload needs native head (--native)"; return false; }
        const NativeEmbed* ne = native_embed();
        if (ne == nullptr) { err = "dflash2: CUDA offload requires native_embed()"; return false; }

        std::vector<int32_t> vocab;
        if (!vocab_file.empty()) {
            if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
                const long size = (std::fseek(vf, 0, SEEK_END) == 0) ? std::ftell(vf) : -1L;
                if (size >= 4 && size % 4 == 0 && std::fseek(vf, 0, SEEK_SET) == 0) {
                    vocab.resize((size_t) size / 4);
                    if (!fread_full_eintr(vocab.data(), vocab.size() * 4, vf)) vocab.clear();
                }
                std::fclose(vf);
            }
        }
        const int64_t row_bytes = (int64_t) head->row_bytes();
        int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
        const int64_t out_rows = vocab.empty() ? head_rows : (int64_t) vocab.size();
        const size_t bytes = (size_t) out_rows * (size_t) row_bytes;
        std::vector<uint8_t> host_head(bytes);

        if (!vocab.empty()) {
            uint8_t* tmp_dev = nullptr;
            if (cudaMalloc((void**) &tmp_dev, bytes) != cudaSuccess) {
                err = "dflash2: temporary gather buffer OOM during CUDA offload bind";
                return false;
            }
            const bool ok_gather = head->is_split()
                ? head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, tmp_dev, err)
                : df2_gather_head_rows(head->weights(), row_bytes, vocab, tmp_dev, err, "dflash2: head gather: ");
            const bool copied = ok_gather && (cudaMemcpy(host_head.data(), tmp_dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            (void) cudaFree(tmp_dev);  // 0 B left on RX 7800 XT!
            if (!copied) {
                if (err.empty()) err = "dflash2: D2H copy failed for CUDA offload draft head";
                return false;
            }
        } else {
            if (cudaMemcpy(host_head.data(), head->weights(), bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "dflash2: D2H copy failed for full draft head";
                return false;
            }
        }

        std::vector<float> mask_emb((size_t) N_, 0.0f);
        if (!ne->copy_row_f32(mask_token_, mask_emb.data())) {
            err = "dflash2: failed reading mask_token embedding for CUDA offload";
            return false;
        }

        const Clock::time_point tb0 = Clock::now();
        uint64_t nv_vram = 0;
        char cerr[512] = {};
        if (!cuda_bind_head_(cuda_handle_, head->type(), host_head.data(), out_rows, row_bytes,
                             vocab.empty() ? nullptr : vocab.data(), mask_emb.data(), &nv_vram, cerr, sizeof(cerr))) {
            err = cerr[0] ? std::string(cerr) : "dflash2: strata_df2_cuda_bind_head failed";
            return false;
        }
        ms_capture = ms_since(tb0);
        cuda_nv_vram_ = nv_vram;
        vram_ = 0;  // 0 B on AMD RX 7800 XT!
        head_type_ = head->type();
        n_dvocab_ = out_rows;
        standard_embed_ = true;
        bound_ = true;
        std::fprintf(stderr, "strata dflash2: %lld-token draft head bound on RTX 3060 (%.1f MiB NV VRAM total, 0.0 MiB AMD VRAM, graphs captured in %.0f ms)\n",
                     (long long) n_dvocab_, (double) cuda_nv_vram_ / 1048576.0, ms_capture);
        return true;
    }
#endif
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }
    if (native_embed() == nullptr && we != nullptr &&
        (we->code_bits <= 0 || we->code_bits > 8 || (8 % we->code_bits) != 0 || we->group_elems <= 0)) {
        err = "dflash2: invalid token_embd quantization metadata";
        return false;
    }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            if (we->code_bits <= 0 || we->code_bits > 8 || (8 % we->code_bits) != 0 || we->group_elems <= 0) return;
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    // STRATA_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no 213 MiB pruned copy, no vocabulary file read)
    // (a head on another card, a layer split's last stage, is not read in place: the pruned copy is gathered there and copied over, as before)
    const bool head_native = Dflash2Drafter::head_native() && (head_device < 0 || head_device == device_);
    const int hs2_req = Dflash2Drafter::head_screen_2bit_mode();
    const bool hs2_ok = hs2_req > 0 && head->head_screen_2bit() != nullptr && N_ == 2048 && head->n_in() == 2048 &&
                        head->type() == 14 && (head_device < 0 || head_device == device_);
    const bool skip_vocab_file = head_native || (hs2_ok && hs2_req == 2);
    if (!vocab_file.empty() && !skip_vocab_file) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            const long size = (std::fseek(vf, 0, SEEK_END) == 0) ? std::ftell(vf) : -1L;
            if (size >= 4 && size % 4 == 0 && std::fseek(vf, 0, SEEK_SET) == 0) {
                vocab.resize((size_t) size / 4);
                if (!fread_full_eintr(vocab.data(), vocab.size() * 4, vf)) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (!vocab.empty()) {
        for (int32_t id : vocab) {
            if (id < 0 || (int64_t) id >= head_rows) {
                err = "dflash2: vocab_file token id out of range";
                return false;
            }
        }
    }
    if (hs2_ok) {
        int hs_k = 256;
        if (::strata::platform::env_flag("STRATA_DF2_HEAD_SCREEN_K", false)) {
            const int v = ::strata::platform::parse_env_int("STRATA_DF2_HEAD_SCREEN_K", 0);
            hs_k = (v <= 64) ? 64 : (v <= 128) ? 128 : 256;
        }
        head_screen_k_ = hs_k;
        const bool pruned = (hs2_req == 1 && !vocab.empty());
        if (pruned) {
            if (vocab.size() > (std::numeric_limits<size_t>::max)() / 4) { err = "dflash2: draft vocabulary size overflow"; return false; }
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
            if (df2_memcpy_nz(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                df2_free_dev(dvocab_);
                err = "dflash2: draft vocabulary upload failed";
                return false;
            }
            vram_ += vocab.size() * 4;
            head_screen_ = kernels::head_screen_2bit_create_view(head->head_screen_2bit(), dvocab_, (int) vocab.size(), hs_k, cs_);
            head_rows = (int64_t) vocab.size();
        } else {
            head_screen_ = kernels::head_screen_2bit_create_view(head->head_screen_2bit(), nullptr, 0, hs_k, cs_);
            head_rows = head->n_out();
        }
        if (head_screen_ == nullptr) {
            df2_free_dev(dvocab_);
            err = "dflash2: failed to create 2-bit screened draft head";
            return false;
        }
        vram_ += kernels::head_screen_2bit_bytes(head_screen_);
    } else {
        const bool share_head_off = ::strata::platform::env_bool("STRATA_DF2_SHARE_HEAD_OFF", false);
        if (!vocab.empty() && shared_.rows != nullptr && !share_head_off && shared_.type == head->type() &&
            shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
            // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, the main head's own layout and type): use them
            dhead_ = const_cast<uint8_t*>(shared_.rows);
            dhead_shared_ = true;
            hw = dhead_;
            head_rows = (int64_t) vocab.size();
        } else if (!vocab.empty()) {
            if (row_bytes <= 0 || vocab.size() > (std::numeric_limits<size_t>::max)() / (size_t) row_bytes ||
                vocab.size() > (std::numeric_limits<size_t>::max)() / 4) {
                err = "dflash2: draft head size overflow";
                return false;
            }
            const size_t bytes = vocab.size() * (size_t) row_bytes;
            if (head_device >= 0 && head_device != device_) {
                // the head is on another card: gather the subset's rows there, copy them over once
                uint8_t* tmp = nullptr;
                {
                    const OnDevice on_head(head_device);
                    if (cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
                        err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                        return false;
                    }
                    if (!df2_gather_head_rows(hw, row_bytes, vocab, tmp, err, "dflash2: head row gather failed on head device: ")) {
                        (void) cudaFree(tmp);
                        return false;
                    }
                }
                if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
                    { const OnDevice on_head(head_device); (void) cudaFree(tmp); }
                    err = "dflash2: the draft vocabulary's head rows do not fit";
                    return false;
                }
                const cudaError_t pe = bytes == 0 ? cudaSuccess : cudaMemcpyPeer(dhead_, device_, tmp, head_device, bytes);
                { const OnDevice on_head(head_device); (void) cudaFree(tmp); }
                if (pe != cudaSuccess) {
                    df2_free_dev(dhead_);
                    err = std::string("dflash2: the head rows' copy to the drafter's card: ") + cudaGetErrorString(pe);
                    return false;
                }
            } else {
                if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) { err = "dflash2: the draft vocabulary's head rows do not fit"; return false; }
                const bool ok_gather = head->is_split()
                    ? head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)
                    : df2_gather_head_rows(hw, row_bytes, vocab, dhead_, err, "dflash2: head row gather failed: ");
                if (!ok_gather) { df2_free_dev(dhead_); return false; }
            }
            vram_ += (uint64_t) bytes;
            hw = dhead_;
            head_rows = (int64_t) vocab.size();
        }
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    standard_embed_ = true;
    if (head_screen_ != nullptr) {
        const bool w6_enabled = ::strata::spec::swift_w6::swift_asm_head2bit_w6_enabled();
        const bool w6_k_ok = ::strata::spec::swift_w6::is_supported_screen_k(head_screen_k_) &&
                             (::strata::spec::swift_w6::kScratchBytes == 0) &&
                             (::strata::spec::swift_w6::kLdsBytes == 0) &&
                             (::strata::spec::swift_w6::kDynamicAllocBytes == 0);
        std::fprintf(stderr, "strata dflash2: %lld-token 2-bit screened draft head (%.1f MiB VRAM, K=%d, exact Q6_K rescore -> top-16, w6_asm=%d k_ok=%d), drafter %.0f MiB of VRAM (%s weights)\n",
                     (long long) n_dvocab_, (double) kernels::head_screen_2bit_bytes(head_screen_) / 1048576.0,
                     head_screen_k_, w6_enabled ? 1 : 0, w6_k_ok ? 1 : 0, (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    } else {
        std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                     (double) (n_dvocab_ * row_bytes) / 1048576.0, dhead_shared_ ? ", the MTP drafter's copy, no second one" : "", (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    }
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; strata_control/drafting.py reads this text from the program to know it can use that pack)
    const bool pred_q4 = (ctx_batch_ && ctx_batch_->ptrs_ready)
        ? ctx_batch_->sel_pred_q4
        : (find("candidate_selector.predecessor_codebook").dtype == "q4_0");
    if (pred_q4)
        std::fprintf(stderr, "strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

#endif  // STRATA_DF2_NO_BIND

#include "dflash2_runtime.inl"
#include "dflash2_ring.inl"

}  // namespace strata::core
