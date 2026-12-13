// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/core/mtp.hpp"
#include "strata/core/zero_sync_decode.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/mtp_head_rule.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/core/sota_mtp_hook.hpp"
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/mtp_distill.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/mtp_q4_packed.hpp"
#if defined(STRATA_USE_HIP)
namespace strata::kernels::mtp_q4_packed {
void project_argmax_prob(const uint8_t* packed, const void* xq, int rows, int cols,
                         const int32_t* dvocab, void* scratch, int32_t* out_ids,
                         float* out_probs, void* stream);
}  // namespace strata::kernels::mtp_q4_packed
#endif

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <vector>
#include "strata/platform/cpu_relax.hpp"
#if defined(__linux__)
#include <sys/stat.h>
#endif

// --mtp-q4: the head rows' and projections' formats, dequantized and requantized at load: with the Strata quant layer (STRATA_OWN_CPU_QUANT) or, as
// before, with ggml-base
#if defined(STRATA_OWN_CPU_QUANT)
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#define STRATA_MTP_Q4 1
#elif defined(STRATA_NATIVE_EXPERTS)
#include "ggml.h"
#define STRATA_MTP_Q4 1
#endif

#ifdef STRATA_MTP_Q4
namespace {
#if defined(STRATA_OWN_CPU_QUANT)
bool mtp_to_float(int type, const void* src, float* dst, int64_t n) {
    return strata::quant::dequant_row((strata::quant::Type) type, src, dst, n);
}
void mtp_quant_q4_0(const float* x, void* dst, int64_t n) { strata::quant::quantize_q4_0_ref(x, dst, n); }
#else
bool mtp_to_float(int type, const void* src, float* dst, int64_t n) {
    const auto* t = ggml_get_type_traits((ggml_type) type);
    if (t == nullptr || t->to_float == nullptr) return false;
    t->to_float(src, dst, n);
    return true;
}
void mtp_quant_q4_0(const float* x, void* dst, int64_t n) { ggml_quantize_chunk(GGML_TYPE_Q4_0, x, dst, 0, 1, n, nullptr); }
#endif
}  // namespace
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend's MTP drafter (metal/src/engine/window.cpp, beside the decode window it reads): load, prefill and
// draft hand over to it; bind has nothing to bind there.
namespace strata::metal_engine {
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
void mtp_bind_state(strata::core::QsaState& st);
bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs, float min_p,
               int* n_drafts, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;

// #783 PR-i: STRATA_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    const char* v = std::getenv("STRATA_MTP_CATCHUP_ALL");
    const bool on = (v != nullptr && v[0] != '\0' && v[0] != '0');
    return on;
}
// STRATA_MTP_Q8_SM60=1 (opt-in, with STRATA_Q8_SM60=1): the drafter's own Q8_0 matrices (the draft head's subset,
// the projections) run on the Pascal GEMV too (the drafts differ in rounding only: the Pascal kernel sums in another
// order; the replies do not depend on the drafts)
#if defined(STRATA_USE_HIP)
constexpr bool mtp_q8_sm60() noexcept { return false; }
#else
bool mtp_q8_sm60() {
    const char* v = std::getenv("STRATA_MTP_Q8_SM60");
    const bool on = (v != nullptr && v[0] == '1');
    return on;
}
#endif
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
        (void) cudaFreeHost(*h);
        *h = nullptr;
        return false;
    }
    return true;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define STRATA_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define STRATA_FILE_TELL64(f) _ftelli64(f)
#else
#define STRATA_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define STRATA_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
#if defined(__linux__)
    struct stat st{};
    if (fstat(fileno(f), &st) != 0 || st.st_size < 0) return false;
    const long long n = (long long) st.st_size;
    strata::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#else
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
#if !defined(_WIN32)
    strata::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#endif
#endif
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

const char* mtp_ggml_type_name(int t) {
    switch (t) {
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 40: return "NVFP4";
        case 42: return "Q2_0";
        default: return "GGML";
    }
}

bool file_size_bytes(const std::string& path, uint64_t& out_bytes) {
#if defined(__linux__)
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || st.st_size < 0) return false;
    out_bytes = (uint64_t) st.st_size;
    return true;
#else
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0) return false;
    out_bytes = (uint64_t) n;
    return true;
#endif
}

}  // namespace

int64_t MtpDrafter::reserve_mib(const std::string& rt_dir, int64_t base_mib) {
    if (rt_dir.empty()) return base_mib;
    uint64_t exp_bytes = 0;
    if (!file_size_bytes(rt_dir + "/experts.bin", exp_bytes)) return base_mib;
    const uint64_t s2_bytes = (uint64_t) strata::core::kCompiledGeometry.n_expert * strata::kernels::cpu::BLOB;
    if (exp_bytes <= s2_bytes) return base_mib;
    const uint64_t extra_mib = ((exp_bytes - s2_bytes) + (1ull << 20) - 1ull) >> 20;
    return base_mib + (int64_t) extra_mib;
}

namespace {
struct MtpTailSyncEntry {
    cudaEvent_t ev = nullptr;
    std::atomic<bool> pending{false};
};
std::mutex& mtp_tail_mu() { static std::mutex m; return m; }
std::unordered_map<const MtpDrafter*, MtpTailSyncEntry>& mtp_tail_map() {
    static std::unordered_map<const MtpDrafter*, MtpTailSyncEntry> mp;
    return mp;
}
// Lock-free single-slot fast path for the active drafter; falls back to mutex+map on miss/cleanup.
std::atomic<const MtpDrafter*> g_mtp_tail_fast_owner{nullptr};
std::atomic<void*> g_mtp_tail_fast_entry{nullptr};

bool mtp_tail_record(const MtpDrafter* self, cudaStream_t cs) {
    if (g_mtp_tail_fast_owner.load(std::memory_order_acquire) == self) {
        auto* e = static_cast<MtpTailSyncEntry*>(g_mtp_tail_fast_entry.load(std::memory_order_relaxed));
        if (e != nullptr && e->ev != nullptr) {
            if (cudaEventRecord(e->ev, cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            e->pending.store(true, std::memory_order_release);
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(mtp_tail_mu());
    auto& e = mtp_tail_map().try_emplace(self).first->second;
    if (e.ev == nullptr) {
        if (cudaEventCreateWithFlags(&e.ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (g_mtp_tail_fast_owner.load(std::memory_order_relaxed) == nullptr) {
        g_mtp_tail_fast_entry.store(&e, std::memory_order_relaxed);
        g_mtp_tail_fast_owner.store(self, std::memory_order_release);
    }
    if (cudaEventRecord(e.ev, cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    e.pending.store(true, std::memory_order_release);
    return true;
}
bool mtp_tail_wait(const MtpDrafter* self, std::string* err) {
    cudaEvent_t ev = nullptr;
    if (g_mtp_tail_fast_owner.load(std::memory_order_acquire) == self) {
        auto* e = static_cast<MtpTailSyncEntry*>(g_mtp_tail_fast_entry.load(std::memory_order_relaxed));
        if (e == nullptr || e->ev == nullptr || !e->pending.exchange(false, std::memory_order_acq_rel)) return true;
        ev = e->ev;
    } else {
        std::lock_guard<std::mutex> lk(mtp_tail_mu());
        auto it = mtp_tail_map().find(self);
        if (it == mtp_tail_map().end() || it->second.ev == nullptr ||
            !it->second.pending.exchange(false, std::memory_order_acq_rel)) {
            return true;
        }
        ev = it->second.ev;
    }
    const cudaError_t se = cudaEventSynchronize(ev);
    if (se != cudaSuccess) {
        if (err) *err = std::string("mtp draft tail sync: ") + cudaGetErrorString(se);
        (void) cudaGetLastError();
        return false;
    }
    return true;
}
void mtp_tail_destroy(const MtpDrafter* self) {
    cudaEvent_t ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(mtp_tail_mu());
        if (g_mtp_tail_fast_owner.load(std::memory_order_relaxed) == self) {
            g_mtp_tail_fast_owner.store(nullptr, std::memory_order_release);
            g_mtp_tail_fast_entry.store(nullptr, std::memory_order_release);
        }
        auto it = mtp_tail_map().find(self);
        if (it != mtp_tail_map().end()) {
            ev = it->second.ev;
            mtp_tail_map().erase(it);
        }
    }
    if (ev != nullptr) (void) cudaEventDestroy(ev);
}

#if defined(STRATA_USE_HIP)
bool mtp_q4_fused_argmax_on() {
    if (const char* v = std::getenv("STRATA_MTP_Q4_FUSED_ARGMAX"); v != nullptr && *v != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}
#endif

// Opt-in adaptive draft length with hysteresis (STRATA_MTP_ADAPTIVE_SPEC=1, Delta-KLD=0.0).
// Tuned for JA (38-40% accept -> cap=1) vs Code/Needle (78% accept -> full max_steps).
bool mtp_adaptive_spec_enabled() {
    const char* v = std::getenv("STRATA_MTP_ADAPTIVE_SPEC");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
float mtp_adaptive_env_f(const char* name, float def, float lo, float hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    return (end != v && *end == '\0' && x >= lo && x <= hi) ? x : def;
}
struct MtpAdaptiveSpec {
    float ema_acc = 0.0f;
    float ema_prop = 0.0f;
    int cur_cap = 0;
    int prev_prop = 0;
    int cooldown = 0;
    int full_streak = 0;
    int64_t last_p = -1;
};
std::mutex& mtp_adaptive_mu() { static std::mutex m; return m; }
std::unordered_map<const MtpDrafter*, MtpAdaptiveSpec>& mtp_adaptive_map() {
    static std::unordered_map<const MtpDrafter*, MtpAdaptiveSpec> mp;
    return mp;
}
void mtp_adaptive_spec_reset(const MtpDrafter* self) {
    if (!mtp_adaptive_spec_enabled()) return;
    std::lock_guard<std::mutex> lk(mtp_adaptive_mu());
    mtp_adaptive_map().erase(self);
}
void mtp_adaptive_spec_destroy(const MtpDrafter* self) {
    std::lock_guard<std::mutex> lk(mtp_adaptive_mu());
    mtp_adaptive_map().erase(self);
}
int mtp_adaptive_spec_cap(const MtpDrafter* self, int64_t p, int a, int max_steps) {
    if (max_steps <= 1 || !mtp_adaptive_spec_enabled()) return max_steps;
    const float lo = mtp_adaptive_env_f("STRATA_MTP_ADAPTIVE_LO", 0.45f, 0.05f, 0.90f);
    const float hi = mtp_adaptive_env_f("STRATA_MTP_ADAPTIVE_HI", 0.62f, lo + 0.05f, 0.98f);
    std::lock_guard<std::mutex> lk(mtp_adaptive_mu());
    auto& st = mtp_adaptive_map()[self];
    if (st.cur_cap <= 0 || p <= st.last_p) {
        st = MtpAdaptiveSpec{};
        st.cur_cap = max_steps;
        return max_steps;
    }
    if (st.prev_prop > 0) {
        const int acc = std::max(0, std::min(a, st.prev_prop));
        constexpr float kAlpha = 0.25f;
        st.ema_acc = (1.0f - kAlpha) * st.ema_acc + kAlpha * (float) acc;
        st.ema_prop = (1.0f - kAlpha) * st.ema_prop + kAlpha * (float) st.prev_prop;
        if (acc == st.prev_prop && st.prev_prop == st.cur_cap) {
            ++st.full_streak;
        } else {
            st.full_streak = 0;
        }
        if (st.cooldown > 0) --st.cooldown;
        if (st.full_streak >= 2 && st.cur_cap < max_steps) {
            ++st.cur_cap;
            st.full_streak = 0;
            st.cooldown = 2;
        } else if (st.cooldown == 0 && st.ema_prop >= 1.5f) {
            const float rate = st.ema_acc / st.ema_prop;
            if (rate < lo && st.cur_cap > 1) {
                --st.cur_cap;
                st.cooldown = 3;
            } else if (rate > hi && st.cur_cap < max_steps) {
                ++st.cur_cap;
                st.cooldown = 3;
            }
        }
    }
    st.cur_cap = std::max(1, std::min(st.cur_cap, max_steps));
    return st.cur_cap;
}
void mtp_adaptive_spec_record(const MtpDrafter* self, int64_t p, int n_proposed) {
    if (!mtp_adaptive_spec_enabled()) return;
    std::lock_guard<std::mutex> lk(mtp_adaptive_mu());
    auto& st = mtp_adaptive_map()[self];
    st.last_p = p;
    st.prev_prop = std::max(0, n_proposed);
}
}  // namespace

MtpDrafter::~MtpDrafter() {
    if (cs_) cudaStreamSynchronize(cs_);
    if (side_) cudaStreamSynchronize(side_);
    mtp_tail_destroy(this);
    mtp_adaptive_spec_destroy(this);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    if (dense4_) cudaFree(dense4_);
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : round_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& kv : bm_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    bm_graphs_.clear();
    bm_used_.clear();
    if (bm_arena_) cudaFree(bm_arena_);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (dinv_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) cudaFreeHost(h_cparams_);
    if (h_chist_) cudaFreeHost(h_chist_);
    if (h_q_) cudaFreeHost(h_q_);
    if (cs_) cudaStreamDestroy(cs_);
    if (side_) cudaStreamDestroy(side_);
    if (sh_fork_) cudaEventDestroy(sh_fork_);
    if (sh_join_) cudaEventDestroy(sh_join_);
    if (owns_weights_ && dense_) {
        for (const auto& t : tensors_)   // the STRATA_MTP_Q8_SM60 registrations first (a no-op for the rest)
            if (t.kind == "q8_0") strata::kernels::native_q8_0_sm60_release(dense_ + t.off);
        cudaFree(dense_);
    }
    if (owns_weights_ && experts_) cudaFree(experts_);
    if (experts_host_) cudaFreeHost(experts_host_);   // the prompt room's host snapshot (the device copy never left)
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (owns_draft_head_ && dhead_) {
        strata::kernels::native_q6_k_unpack(dhead_);
        strata::kernels::native_q8_0_sm60_release(dhead_);
        cudaFree(dhead_);
    }
    if (owns_draft_head_ && dvocab_) cudaFree(dvocab_);
    if (ev_chain_) cudaEventDestroy(ev_chain_);
    for (cudaEvent_t e : ev_step_) if (e) cudaEventDestroy(e);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_force_, h_floor_,
                     h_bm_tok_, h_bm_step_, h_bm_pos_, h_bm_out_, h_bm_prob_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}
const void* MtpDrafter::wq(const char* name, int& type) const {
    if (dense4_ != nullptr)
        for (const auto& e : q4_off_)
            if (e.first == name) { type = GGML_Q4_0; return dense4_ + e.second; }
    type = GGML_Q8_0;
    return q8(name);
}

#include "mtp_load_bind.inl"
#include "mtp_bind_record.inl"
#include "mtp_prefill_draft.inl"
#include "mtp_batch_slots.inl"

}  // namespace strata::core
