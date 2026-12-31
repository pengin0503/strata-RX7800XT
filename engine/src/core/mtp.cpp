// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/core/mtp.hpp"
#include "strata/kernels/mtp_attn_live_chunks.hpp"
#include "strata/core/mtp_row_flow.hpp"
#include "strata/core/mtp_graph_retry.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/mtp_dense_io.hpp"
#include "strata/core/zero_sync_decode.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/mtp_head_rule.hpp"
#include "strata/core/pin_budget.hpp"
#include "../spec/strata_0236_partial_mtp_budget.hpp"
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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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

bool env_flag_exact_1(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
bool env_flag_1(const char* name) noexcept {
    return env_flag_exact_1(name);
}
bool env_flag_exact_0(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}
// Safe bounded tri-state integer env parser (no static latching, no raw atoi):
// returns -1 when unset/empty, 0 when parsed integer is 0 or invalid/overflow, 1 when non-zero.
int env_tristate_int(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return -1;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE) return 0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return 0;
    return parsed != 0 ? 1 : 0;
}
bool env_flag_nonempty_nonzero(const char* name) noexcept {
    return env_tristate_int(name) > 0;
}
bool env_flag_nonzero(const char* name, bool default_val) noexcept {
    const int st = env_tristate_int(name);
    return st < 0 ? default_val : (st != 0);
}
// #783 PR-i: STRATA_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() noexcept {
    static const bool cached = env_flag_nonempty_nonzero("STRATA_MTP_CATCHUP_ALL");
    return cached;
}
// STRATA_MTP_Q8_SM60=1 (opt-in, with STRATA_Q8_SM60=1): run the drafter's own Q8_0 matrices on the Pascal GEMV
#if defined(STRATA_USE_HIP)
constexpr bool mtp_q8_sm60() noexcept { return false; }
#else
bool mtp_q8_sm60() { return env_flag_1("STRATA_MTP_Q8_SM60"); }
#endif
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    bool overflow = false;
    template <typename T> T* take(uint64_t n) {
        constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
        if (overflow || n > (kMax - 255ull) / sizeof(T)) {
            overflow = true;
            return nullptr;
        }
        const uint64_t step = (n * sizeof(T) + 255ull) & ~255ull;
        if (step > kMax - used) {
            overflow = true;
            return nullptr;
        }
        T* p = base ? (T*) (base + used) : nullptr;
        used += step;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    if (bytes > 0) std::memset(*h, 0, bytes);
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
        strata::core::host_free_guarded(*h);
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

struct FileCloser {
    FILE* f;
    ~FileCloser() { if (f != nullptr) std::fclose(f); }
};

bool opened_file_size(FILE* f, uint64_t& n) {
#if defined(__linux__)
    struct stat st{};
    if (fstat(fileno(f), &st) != 0 || st.st_size < 0 || !S_ISREG(st.st_mode)) return false;
    n = (uint64_t) st.st_size;
#else
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long end = (long long) STRATA_FILE_TELL64(f);
    if (end < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
    n = (uint64_t) end;
#endif
    return true;
}

// Read directly into the int32 array retained for host diagnostics.
// As before, an absent, incomplete or empty file selects the full head.
MtpVocabSpan read_vocab(const std::string& path, int64_t full_vocab, std::vector<int32_t>& ids) {
    FileCloser file{std::fopen(path.c_str(), "rb")};
    uint64_t bytes = 0;
    if (!file.f || !opened_file_size(file.f, bytes)) return MtpVocabSpan::unavailable;
    const auto span = mtp_vocab_span(bytes, full_vocab);
    if (span != MtpVocabSpan::valid) return span;
    if (bytes / sizeof(int32_t) > ids.max_size()) return MtpVocabSpan::too_large;
#if !defined(_WIN32)
    strata::platform::advise_willneed(fileno(file.f), 0, bytes);
#endif
    ids.resize(std::size_t(bytes / sizeof(int32_t)));
    mtp_dense_io::Reader reader(file.f, nullptr);
    if (reader.read(reinterpret_cast<uint8_t*>(ids.data()), size_t(bytes))) return MtpVocabSpan::valid;
    ids.clear();
    return MtpVocabSpan::unavailable;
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
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    out_bytes = (uint64_t) st.st_size;
    return true;
#else
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    FileCloser closer{f};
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
    const uint64_t diff = exp_bytes - s2_bytes;
    const uint64_t extra_mib = ((diff - 1ull) >> 20) + 1ull;
    const int64_t max_i64 = (std::numeric_limits<int64_t>::max)();
    const uint64_t room = (base_mib < max_i64) ? static_cast<uint64_t>(max_i64 - base_mib) : 0ull;
    return (extra_mib >= room) ? max_i64 : (base_mib + static_cast<int64_t>(extra_mib));
}

[[maybe_unused]] inline ::strata::spec::PartialMtpConfig mtp_partial_budget_for_vram(
    uint64_t total_vram_bytes,
    uint32_t requested_depth,
    bool use_anchor_reuse = false) noexcept {
    const ::strata::spec::PartialMtpConfig cfg =
        ::strata::spec::plan_partial_mtp_for_vram(total_vram_bytes);
    const ::strata::spec::PingPongGraphDepthPlan plan =
        ::strata::spec::PingPongGraphDepthPlan::build(requested_depth, use_anchor_reuse);
    (void) plan.is_valid();
    return cfg;
}

bool MtpDrafter::record_tail() {
    return tail_fence_.record([]() {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return cudaEvent_t{};
        }
        return ev;
    }, [this](cudaEvent_t ev) {
        if (cudaEventRecord(ev, cs_) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    });
}

bool MtpDrafter::wait_tail(std::string* err) {
    return tail_fence_.wait([err](cudaEvent_t ev) {
        const auto status = cudaEventSynchronize(ev);
        if (status == cudaSuccess) return true;
        if (err) *err = std::string("mtp draft tail sync: ") + cudaGetErrorString(status);
        (void) cudaGetLastError();
        return false;
    });
}

namespace {
#if defined(STRATA_USE_HIP)
bool mtp_q4_fused_argmax_on() noexcept {
    static const bool cached = env_flag_nonzero("STRATA_MTP_Q4_FUSED_ARGMAX", true);
    return cached;
}
#endif

// Opt-in adaptive draft length with hysteresis (STRATA_MTP_ADAPTIVE_SPEC=1, Delta-KLD=0.0).
// Tuned for JA (38-40% accept -> cap=1) vs Code/Needle (78% accept -> full max_steps).
bool mtp_adaptive_spec_enabled() noexcept {
    static const bool cached = env_flag_exact_1("STRATA_MTP_ADAPTIVE_SPEC");
    return cached;
}
float mtp_adaptive_env_f(const char* name, float def, float lo, float hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    return (end != v && *end == '\0' && std::isfinite(x) && x >= lo && x <= hi) ? x : def;
}
int mtp_adaptive_spec_cap_enabled(MtpAdaptiveSpec& st, int64_t p, int a, int max_steps) noexcept {
    if (max_steps <= 1) return max_steps;
    static const float lo = mtp_adaptive_env_f("STRATA_MTP_ADAPTIVE_LO", 0.45f, 0.05f, 0.90f);
    static const float hi_def = (std::max)(0.62f, (std::min)(0.98f, lo + 0.05f));
    static const float hi = mtp_adaptive_env_f("STRATA_MTP_ADAPTIVE_HI", hi_def, lo + 0.05f, 0.98f);
    return st.cap(p, a, max_steps, lo, hi);
}
}  // namespace

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (side_) cudaStreamSynchronize(side_);
    tail_fence_.release([](cudaEvent_t ev) { (void) cudaEventDestroy(ev); });
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    for (auto& e : pair_exec_) if (e) (void) cudaGraphExecDestroy(e);
#endif
    for (auto& e : round_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_c_) if (e) cudaGraphExecDestroy(e);
    bm_graphs_.clear([](cudaGraphExec_t exec) { if (exec) cudaGraphExecDestroy(exec); });
    if (bm_arena_) cudaFree(bm_arena_);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (dinv_ && !borrowed_inverse_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) strata::core::host_free_guarded(h_cparams_);
    if (h_chist_) strata::core::host_free_guarded(h_chist_);
    if (h_q_) strata::core::host_free_guarded(h_q_);
    if (cs_) cudaStreamDestroy(cs_);
    if (side_) cudaStreamDestroy(side_);
    if (sh_fork_) cudaEventDestroy(sh_fork_);
    if (sh_join_) cudaEventDestroy(sh_join_);
    if (owns_weights_ && dense4_) cudaFree(dense4_);
    if (owns_weights_ && dense_) {
        for (size_t i = 0; i < kMtpDenseQ8Count; ++i) {  // only validated live projections could be registered
            const auto& t = dense_plan_.slots[i];
            if (t.bytes) strata::kernels::native_q8_0_sm60_release(dense_ + t.off);
        }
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
    for (void* h : hosts) if (h) strata::core::host_free_guarded(h);
}

const void* MtpDrafter::tensor_native(const char* name, std::string_view kind) const {
    if (!dense_ || !name) return nullptr;
    const auto id = mtp_dense_id(name);
    return id != MtpDenseId::Count && mtp_dense_kind(id) == kind && dense_plan_[id].bytes ? dense_ + dense_plan_[id].off : nullptr;
}

const float* MtpDrafter::f32(MtpDenseId id) const {
    return reinterpret_cast<const float*>(dense_ + dense_plan_[id].off);
}
const uint16_t* MtpDrafter::bf16(MtpDenseId id) const {
    return reinterpret_cast<const uint16_t*>(dense_ + dense_plan_[id].off);
}
const void* MtpDrafter::wq(MtpDenseId id, int& type) const {
    if (size_t(id) >= kMtpDenseQ8Count) {
        type = -1;
        return nullptr;
    }
    if (dense4_ != nullptr) {
        type = GGML_Q4_0;
        return dense4_ + q4_off_[size_t(id)];
    }
    type = GGML_Q8_0;
    return dense_ + dense_plan_[id].off;
}

#include "mtp_load_bind.inl"
#include "mtp_bind_record.inl"
#include "mtp_prefill_draft.inl"
#include "mtp_batch_slots.inl"

}  // namespace strata::core
