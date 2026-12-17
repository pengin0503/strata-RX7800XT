// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"
#include "strata/core/df2_round_profile.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/dflash2_selector_layout.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/df2_causal_prefix.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/cpu/swift_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string_view>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    *h = nullptr;
    *d = nullptr;
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess || *h == nullptr) {
        (void) cudaGetLastError();
        *h = nullptr;
        return false;
    }
    std::memset(*h, 0, bytes);
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess || *d == nullptr) {
        (void) cudaFreeHost(*h);
        (void) cudaGetLastError();
        *h = nullptr;
        *d = nullptr;
        return false;
    }
    return true;
}

bool fread_full_eintr(void* dst, size_t n, std::FILE* f) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        errno = 0;
        const size_t got = std::fread(out + done, 1, n - done, f);
        done += got;
        if (done == n) return true;
        if (std::ferror(f) && errno == EINTR) {
            std::clearerr(f);
            continue;
        }
        return false;
    }
    return true;
}

bool df2_hip_graph_disabled() {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    const char* v = std::getenv("STRATA_HIP_GRAPH");
    return !(v != nullptr && v[0] == '1' && v[1] == '\0');
#else
    const char* v = std::getenv("STRATA_HIP_GRAPH");
    return v != nullptr && v[0] == '0' && v[1] == '\0';
#endif
}

bool df2_ring_stats_enabled() {
    return std::getenv("STRATA_DF2_RING_STATS") != nullptr;
}

bool df2_env_flag(const char* name, bool default_on) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return default_on;
    return default_on ? (e[0] != '0') : (e[0] == '1');
}

bool df2_validate_quant_tensor(int64_t rows, int64_t cols, uint64_t bytes, uint64_t block_bytes, uint64_t& elems) {
    if (rows <= 0 || cols <= 0 || (uint64_t) rows > (std::numeric_limits<uint64_t>::max)() / (uint64_t) cols)
        return false;
    elems = (uint64_t) rows * (uint64_t) cols;
    if ((elems % 32ULL) != 0) return false;
    const uint64_t blocks = elems / 32ULL;
    return blocks <= bytes / block_bytes;
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    if (prefix_probe_ && prefix_completed_ && prefix_drafts_ > 0) {
        std::fprintf(stderr, "strata dflash2: causal prefix mode=%d physical=8 active=%d drafts=%d layers=1 completed=%llu ineligible=%llu digest=%016llx\n",
                     prefix_mode_, prefix_drafts_ + 1, prefix_drafts_, (unsigned long long) prefix_completed_,
                     (unsigned long long) prefix_ineligible_, (unsigned long long) prefix_digest_);
    }
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs2_) cudaStreamSynchronize(cs2_);
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    if (h_logq_) cudaFreeHost(h_logq_);
    if (h_logd_) cudaFreeHost(h_logd_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (!blob_shared_) fr(blob_);
    fr(landing_); if (dpend_) cudaFreeHost(dpend_); fr(tag_); fr(d_meta_); fr(xq_); fr(xil_); fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rope_inv_);
    for (int l = 0; l < 8; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(o_);
    fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
    if (!dhead_shared_ && !blob_shared_) { fr(dvocab_); fr(dhead_); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_hs_) if (e) cudaEventDestroy(e);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
    free_ctx_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;

    // Lazy batched context scratch (allocated on demand by ensure_ctx_batch())
    bool batch_ready = false;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* deferred_landing = nullptr; // allocated only after a batched replay is selected
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};

    // Pre-resolved tensor pointers (populated once in load() / clone_alloc() -> alloc())
    struct MatDesc {
        const void* w = nullptr;
        int rows = 0;
        int cols = 0;
        bool q4 = false;
    };
    struct LayerPtrs {
        const float* input_layernorm = nullptr;
        const float* post_attention_layernorm = nullptr;
        const float* base_a = nullptr;
        const float* base_m = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        MatDesc akp;
        MatDesc mkp;
        MatDesc q_proj;
        MatDesc k_proj;
        MatDesc v_proj;
        MatDesc o_proj;
        MatDesc gate_proj;
        MatDesc up_proj;
        MatDesc down_proj;
    };
    bool ptrs_ready = false;
    LayerPtrs layers[8];
    MatDesc fc;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    MatDesc sel_hidden_proj;
    const uint16_t* sel_pred_cb = nullptr;
    const uint16_t* sel_succ_cb = nullptr;
    bool sel_pred_q4 = false;

    // Reusable pinned host staging buffers for rebuild() (allocated on demand, freed in destructor)
    int8_t* rb_hq = nullptr;
    float* rb_hd = nullptr;
    int32_t* rb_hpos = nullptr;
    size_t rb_hcap = 0;
    std::vector<int32_t> rb_pos_scratch;

    static bool gemm1(const MatDesc& m0, float* o0, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool grid = false) {
        const kernels::Df2Mat mats[1] = {kernels::Df2Mat{m0.w, o0, m0.rows, m0.q4}};
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (grid && kernels::df2_swift_context_grid(mats, 1, xq, xd, m0.cols, ncols, cs)) return true;
#else
        (void) grid;
#endif
        kernels::df2_gemm(mats, 1, xq, xd, m0.cols, ncols, cs);
        return false;
    }
    static bool gemm2(const MatDesc& m0, const MatDesc& m1, float* o0, float* o1, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool grid = false) {
        const kernels::Df2Mat mats[2] = {
            kernels::Df2Mat{m0.w, o0, m0.rows, m0.q4},
            kernels::Df2Mat{m1.w, o1, m1.rows, m1.q4},
        };
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (grid && kernels::df2_swift_context_grid(mats, 2, xq, xd, m0.cols, ncols, cs)) return true;
#else
        (void) grid;
#endif
        kernels::df2_gemm(mats, 2, xq, xd, m0.cols, ncols, cs);
        return false;
    }
    static void gemm3(const MatDesc& m0, const MatDesc& m1, const MatDesc& m2, float* o0, float* o1, float* o2, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd) {
        const kernels::Df2Mat mats[3] = {
            kernels::Df2Mat{m0.w, o0, m0.rows, m0.q4},
            kernels::Df2Mat{m1.w, o1, m1.rows, m1.q4},
            kernels::Df2Mat{m2.w, o2, m2.rows, m2.q4},
        };
        kernels::df2_gemm(mats, 3, xq, xd, m0.cols, ncols, cs);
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
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(pos); fr(rt); fr(xqc); fr(xdc); fr(fcy); fr(kc); fr(vc); fr(deferred_landing);
        for (int i = 0; i < 2; ++i) {
            if (h_logq[i]) { cudaFreeHost(h_logq[i]); h_logq[i] = nullptr; }
            if (h_logd[i]) { cudaFreeHost(h_logd[i]); h_logd[i] = nullptr; }
            if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
        }
        batch_ready = false;
    }

    void free_rb_host() {
        if (rb_hq) { cudaFreeHost(rb_hq); rb_hq = nullptr; }
        if (rb_hd) { cudaFreeHost(rb_hd); rb_hd = nullptr; }
        if (rb_hpos) { cudaFreeHost(rb_hpos); rb_hpos = nullptr; }
        rb_hcap = 0;
    }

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
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok) {
            ok = cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * N_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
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
            for (cudaEvent_t e : prof_->events)
                if (e != nullptr) (void) cudaEventDestroy(e);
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
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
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
        L_ <= 0 || L_ > 8 || group_ <= 0 || (N_ % group_ != 0) || I_ <= 0 || window_ < 0 || window_ + 16 > kRing) {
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
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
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
        if (!fread_full_eintr(stage.data(), (size_t) t.bytes, f)) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            uint64_t elems = 0;
            if (!df2_validate_quant_tensor(t.rows, t.cols, t.bytes, 34ULL, elems)) { err = "dflash2: invalid q8_0 tensor dimensions"; return false; }
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + elems, (int) t.cols, (int64_t) (elems / 32ULL), nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            uint64_t elems = 0;
            if (!df2_validate_quant_tensor(t.rows, t.cols, t.bytes, 18ULL, elems)) { err = "dflash2: invalid q4_0 tensor dimensions"; return false; }
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + elems / 2ULL, (int) t.cols, (int64_t) (elems / 32ULL), nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
            q4_ = true;
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    if (!ctx_batch_) ctx_batch_ = new CtxBatch();
    if (!ctx_batch_->resolve(*this, err)) return false;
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
    const bool prof_on = df2_env_flag("STRATA_DF2_PROFILE", false);
    const bool timing_on = df2_env_flag("STRATA_DF2_TIMING", false);
    if (prof_on) prof_ = new Prof();
    if (timing_on) {
        if (cudaEventCreate(&ev_a_) == cudaSuccess && cudaEventCreate(&ev_b_) == cudaSuccess) {
            timing_ = true;
        } else {
            if (ev_a_) { (void) cudaEventDestroy(ev_a_); ev_a_ = nullptr; }
            if (ev_b_) { (void) cudaEventDestroy(ev_b_); ev_b_ = nullptr; }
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
    if (!ctx_batch_) ctx_batch_ = new CtxBatch();
    if (!ctx_batch_->ptrs_ready && !ctx_batch_->resolve(*this, err)) return false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* warm = std::getenv("STRATA_DF2_WARM_CAP");
    const bool warm_trial = warm && (warm[0] == '0' || warm[0] == '1') && !warm[1];
    const char* mask = std::getenv("STRATA_DF2_MASK_REUSE");
    const bool mask_trial = mask && (mask[0] == '0' || mask[0] == '1') && !mask[1];
    const char* reuse = std::getenv("STRATA_DF2_SELECTOR_REUSE");
    const char* topk = std::getenv("STRATA_DF2_TOPK_LANE_WINNERS");
    const char* prefix = std::getenv("STRATA_DF2_CAUSAL_PREFIX");
    const char* grid = std::getenv("STRATA_DF2_CONTEXT_GRID");
    const char* replay = std::getenv("STRATA_DF2_CATCHUP_64");
    const char* final_writes = std::getenv("STRATA_DF2_FINAL_WRITES");
    const bool swift_batch =
        std::string_view(kGeometryName) == "q4_lite" && N_ == 2048 && NKV_ == 2 && NH_ == 16 &&
        L_ == 5 && HD_ == 128 && I_ == 6144 && taps_.size() == 5 && vocab_ == 248320 &&
        !std::getenv("STRATA_DF2_SKIP") && !std::getenv("STRATA_DF2_DUMP") &&
        !std::getenv("STRATA_DF2_GEMM") && !std::getenv("STRATA_DF2_GEMM4");
    const bool final_writes_trial = final_writes && (final_writes[0] == '0' || final_writes[0] == '1') &&
        !final_writes[1] && swift_batch && group_ == 16;
    const bool replay_trial = replay && (replay[0] == '0' || replay[0] == '1') && !replay[1] && swift_batch;
    const bool grid_trial = grid && (grid[0] == '0' || grid[0] == '1') && !grid[1] && swift_batch;
    const char* tail = std::getenv("STRATA_DF2_CONTEXT_TAIL");
    const bool tail_trial = tail && (tail[0] == '0' || tail[0] == '1') && !tail[1];
    const char* probe = std::getenv("STRATA_AB_DECODE_PROBE");
    const bool observe = probe && std::strcmp(probe, "1") == 0;
    probe_selector_ = observe && reuse && (reuse[0] == '0' || reuse[0] == '1') && !reuse[1];
    const bool topk_trial = topk && (topk[0] == '0' || topk[0] == '1') && !topk[1];
    const bool reuse_trial = reuse && std::strcmp(reuse, "1") == 0;
    const bool prefix_trial = prefix && (prefix[0] == '0' || prefix[0] == '1') && !prefix[1];
    if ((warm_trial || mask_trial || reuse_trial || topk_trial || prefix_trial || tail_trial || grid_trial || replay_trial || final_writes_trial) && N_ == 2048) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, device_) != hipSuccess) (void)hipGetLastError();
        else if (p.warpSize == 32 && kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) {
            warm_mode_ = warm_trial ? warm[0] - '0' : -1;
            mask_mode_ = mask_trial ? mask[0] - '0' : -1;
            mask_probe_ = mask_trial && observe;
            reuse_selector_ = reuse_trial;
            topk_lane_winners_ = topk_trial && topk[0] == '1';
            topk_probe_ = topk_trial && observe;
            prefix_mode_ = prefix_trial ? prefix[0] - '0' : -1;
            prefix_probe_ = prefix_trial && observe;
            context_tail_mode_ = tail_trial ? tail[0] - '0' : -1;
            context_tail_probe_ = tail_trial && observe;
            context_grid_mode_ = grid_trial ? grid[0] - '0' : -1;
            context_grid_probe_ = grid_trial && observe;
            deferred_batch_mode_ = replay_trial ? replay[0] - '0' : -1;
            deferred_batch_probe_ = replay_trial && observe;
            final_writes_mode_ = final_writes_trial ? final_writes[0] - '0' : -1;
            final_writes_probe_ = final_writes_trial && observe;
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
    cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4);
    kernels::df2_rope_inv(theta_, rope_inv_, nullptr);
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    cudaMemset(xqp_, 0, (size_t) 5 * N_ * 8 + 4096);
    cudaMemset(xdp_, 0, ((size_t) 5 * N_ / 32 * 8 + 64) * 4);
    cudaMemset(xqc_, 0, (size_t) 5 * N_ * 8 + 4096);
    cudaMemset(xdc_, 0, ((size_t) 5 * N_ / 32 * 8 + 64) * 4);
    for (int l = 0; l < L_; ++l) { cudaMemset(kring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); cudaMemset(vring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    standard_embed_ = false;  // bind_raw can provide a position-dependent embedding callback
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (vocab.size() > (std::numeric_limits<size_t>::max)() / 4) { err = "dflash2: draft vocabulary size overflow"; return false; }
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
            if (cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaFree(dvocab_);
                dvocab_ = nullptr;
                err = "dflash2: draft vocabulary upload failed";
                return false;
            }
            vram_ += vocab.size() * 4;
        }
    }
    if (n_dvocab_ <= 0 || (n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    if ((uint64_t) n_dvocab_ > (std::numeric_limits<size_t>::max)() / ((uint64_t) kDrafts * 4ULL)) { err = "dflash2: draft logits size overflow"; return false; }
    if (!logits_) {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    }
    bound_ = true;
    return true;
}

#ifndef STRATA_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with the peer API
bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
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
    if (!vocab_file.empty() && !head_native) {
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
    const char* share_head_off_env = std::getenv("STRATA_DF2_SHARE_HEAD_OFF");
    const bool share_head_off = (share_head_off_env != nullptr && share_head_off_env[0] != '\0' && share_head_off_env[0] != '0');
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
        int32_t* dv = nullptr;
        {
            const OnDevice on_head(head_device);
            if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
                if (dv) (void) cudaFree(dv);
                err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                return false;
            }
            const cudaError_t ce1 = cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            if (ce1 == cudaSuccess) {
                kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
            }
            const cudaError_t ce2 = (ce1 == cudaSuccess) ? cudaDeviceSynchronize() : ce1;
            (void) cudaFree(dv);
            if (ce2 != cudaSuccess) {
                (void) cudaFree(tmp);
                err = std::string("dflash2: head row gather failed on head device: ") + cudaGetErrorString(ce2);
                return false;
            }
        }
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            { const OnDevice on_head(head_device); (void) cudaFree(tmp); }
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        const cudaError_t pe = cudaMemcpyPeer(dhead_, device_, tmp, head_device, bytes);
        { const OnDevice on_head(head_device); (void) cudaFree(tmp); }
        if (pe != cudaSuccess) {
            (void) cudaFree(dhead_);
            dhead_ = nullptr;
            err = std::string("dflash2: the head rows' copy to the drafter's card: ") + cudaGetErrorString(pe);
            return false;
        }
        } else if (head->is_split()) {
            if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
                err = "dflash2: the draft vocabulary's head rows do not fit";
                return false;
            }
            if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)) {
                cudaFree(dhead_);
                dhead_ = nullptr;
                return false;
            }
        } else {
            int32_t* dv = nullptr;
        if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            if (dv) (void) cudaFree(dv);
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        const cudaError_t ce1 = cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        if (ce1 == cudaSuccess) {
            kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        }
        const cudaError_t ce2 = (ce1 == cudaSuccess) ? cudaDeviceSynchronize() : ce1;
        (void) cudaFree(dv);
        if (ce2 != cudaSuccess) {
            (void) cudaFree(dhead_);
            dhead_ = nullptr;
            err = std::string("dflash2: head row gather failed: ") + cudaGetErrorString(ce2);
            return false;
        }
        }
        vram_ += (uint64_t) bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    standard_embed_ = true;
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / 1048576.0, dhead_shared_ ? ", the MTP drafter's copy, no second one" : "", (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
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
