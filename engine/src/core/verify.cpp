// src/core/verify.cpp - see include/strata/core/verify.hpp.
// HostGraphLaunch (RX 7800 XT gfx1101, ROCm 10.2 / HIP, Ubuntu 24.04.5 LTS exclusive):
// STRATA_VERIFY_ASYNC_LAUNCH=1 launches from a helper thread; STRATA_LAUNCH_PROBE=1 logs launch timing.
#define STRATA_VERIFY_HGL 1
#include "strata/core/batch_rows.hpp"
#include "strata/core/pending_cuda_error.hpp"
#include "strata/core/mtp_expert_prefetch.hpp"
#include "strata/kernels/swift_mall_cold.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/device_hits_plan.hpp"
#include "strata/core/cold_dynamic_topk.hpp"
#include "strata/core/swift_resident.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/zero_copy_moe_mailbox.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa_wide_masks.hpp"
#include "strata/kernels/gdn_commit_log.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/core/verify.hpp"
#include "verify_logprob_rows.hpp"
#include "verify_sparse_quality_dump.hpp"
#include "strata/core/verify_roctx.hpp"
#include "strata/core/verify_residency.hpp"
#include "strata/core/verify_mapped.hpp"
#include "strata/core/verify_sample_tail.hpp"
#include "strata/core/verify_proposal_inputs.hpp"
#include "strata/core/verify_commit_words.hpp"
#include "strata/core/external_runtime_sched_adapt.hpp"
#include "strata/core/ple_window_copy.hpp"
#include "strata/core/split_handoff_copy.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/alesha_v3_loop.hpp"
#include "strata/kernels/alesha_v3_kernels.hpp"
#include "strata/core/window_evict.hpp"
#include "strata/core/expert_nibble.hpp"
#if defined(STRATA_HIP_NIBBLE_MIRROR)
#include "strata/core/swift_nibble_mirror.hpp"
#endif
#include "strata/core/pin_budget.hpp"
#include "strata/core/host_graph_launch.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#include "../spec/strata_0236_dual_suffix_drafter.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/core/sota_verify_hook.hpp"
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/mtp_distill.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/slot_sample_runs.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

// Wave s11p77: live compile-time & helper bindings for Wave 5 verify/shift invariants.
static_assert(::strata::gfx1101::ext_wave5::in_place_shift_requires_wg_barrier(64u));
static_assert(::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::kRdna3TreeThreads == 256u);
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/cpu/swift_layout.hpp"
#endif
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/mmvf_tile2.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_fold_once.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/megakernel.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/kernels/head_screen_2bit.hpp"
#include "strata/kernels/q6_head_reduce.hpp"
#include "strata/kernels/lm_head_lora.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "kv_disk_backing.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/fetch_tiles.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include "strata/platform/cpu_relax.hpp"
#include "strata/platform/host_helpers.hpp"

namespace strata::core {
#include "verify_helpers.inl"
#include "verify_init.inl"
#include "verify_record.inl"
#include "verify_capture.inl"
namespace {

inline bool verify_env_eq_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool verify_env_starts_with_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

inline bool verify_env_flag_nonzero(const char* name) noexcept {
    return ::strata::platform::parse_env_int(name, 0) != 0;
}

inline int verify_env_int_clamped(const char* name, int fallback, int lo, int hi) noexcept {
    if (!::strata::platform::env_flag(name)) return fallback;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno != 0) return fallback;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<int>(parsed);
}

// High-water-mark host scratch buffer for logit readback: eliminates per-step
// heap allocations and avoids shrink/zero-fill churn as T varies across windows.
inline std::vector<float>& verify_scratch_logits_vec() {
    thread_local std::vector<float> buf;
    return buf;
}

inline float* verify_scratch_logits_buf(size_t need) {
    auto& buf = verify_scratch_logits_vec();
    if (buf.size() < need) buf.resize(need);
    return buf.data();
}

inline uint64_t verify_wave5_cycle_key(int64_t pos0, int T, const int32_t* tokens) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) noexcept { h ^= v; h *= 1099511628211ull; };
    mix(static_cast<uint64_t>(pos0));
    mix(static_cast<uint64_t>(T));
    if (tokens != nullptr && T > 0) {
        for (int i = 0; i < T; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
    }
    return h;
}

struct VerifierWave5State {
    ::strata::gfx1101::ext_wave5::DraftExtendCycleMetadataGate meta_gate{};
    ::strata::gfx1101::ext_wave5::DualEventStepGate commit_gate{};
    bool presized_pool{false};
};

inline VerifierWave5State& verify_wave5_state(const Verifier* self) noexcept {
    thread_local const Verifier* last_key = nullptr;
    thread_local VerifierWave5State* last_val = nullptr;
    if (self == last_key && last_val != nullptr) return *last_val;
    thread_local std::map<const Verifier*, VerifierWave5State> states;
    VerifierWave5State& ref = states[self];
    last_key = self;
    last_val = &ref;
    return ref;
}

inline void verify_wave5_presize_post_verify_pool(
    VerifierWave5State& w5,
    int max_t,
    int64_t n_vocab,
    bool sampled,
    bool has_max_top_k) {
    if (w5.presized_pool || !sampled || n_vocab <= 0 || max_t <= 0) return;
    w5.presized_pool = true;
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    ::strata::gfx1101::ext_wave5::PostVerifyPresizeInput in{};
    in.max_requests = 1u;
    in.tokens_per_request = static_cast<uint32_t>(max_t);
    in.sampled_vocab = static_cast<uint32_t>(
        (std::min)(n_vocab, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
    in.num_buffers = 2u;
    in.free_vram_bytes = static_cast<uint64_t>(free_vram);
    in.all_greedy = !sampled;
    in.has_max_top_k = has_max_top_k;
    const uint64_t presize_bytes = ::strata::gfx1101::ext_wave5::post_verify_pool_presize_bytes(in);
    if (presize_bytes > 0ull) {
        const size_t target_floats = static_cast<size_t>(presize_bytes / sizeof(float));
        auto& buf = verify_scratch_logits_vec();
        if (buf.capacity() < target_floats) buf.reserve(target_floats);
    }
}

}  // namespace

bool Verifier::packed_ple_window(int T) const {
    return swift_verify_ple_q8_ && !batch_rec_ && !split_ && T > 0 &&
           static_cast<size_t>(T) <= strata::kernels::PleTable::kVerifyQ8Tokens;
}

bool Verifier::gather_ple_window(const uint32_t* rows, int T, std::string& err) {
    if (T <= 0) return true;
    if (rows == nullptr || ss_ == nullptr || ss_->ple.table == nullptr || h_ple_ == nullptr) {
        err = "verify: null PLE gather state";
        return false;
    }
    auto& table = *ss_->ple.table;
    if (!packed_ple_window(T)) return table.gather_batch(rows, static_cast<size_t>(T), h_ple_, err);
    constexpr size_t stride = strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES_Q8_0;
    if (!table.gather_verify_q8(rows, static_cast<size_t>(T), reinterpret_cast<uint8_t*>(h_ple_),
                                static_cast<size_t>(T) * stride, err)) return false;
    static std::atomic<bool> logged{false};
    if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr, "strata verify: Swift packed Q8_0 PLE active: %zu bytes/token vs 8192 FP32\n", stride);
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const bool measure = spec_measure_;
    // Clear this borrow and propagated stage borrows on every exit.
    struct ProposalBorrow {
        Verifier* verifier;
        bool active;
        ~ProposalBorrow() { if (active) verifier->set_spec_q(nullptr, 0); }
    } proposal_borrow{this, measure};
    if (measure && (T < 1 || T > strata::kernels::kVerifyMaxT ||
                    spec_nq_ < 0 || spec_nq_ > T || (spec_nq_ > 0 && spec_q_ == nullptr))) {
        err = "verify: proposal row count/pointer is invalid"; return false;
    }
    if (measure && (!head_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f)) {
        err = "verify: proposal requires sampled head"; return false;
    }
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (tokens == nullptr || out == nullptr || g_ == nullptr || ss_ == nullptr || wt_ == nullptr) { err = "verify: null input or uninitialized state"; return false; }
    // a layer split's hand-off buffers hold kVerifyMaxT rows
    if (T > kVerifyMaxT && (next_ != nullptr || lb_ > 0)) { err = "verify: windows past 8 tokens need one stage"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (ss.qsa_states == nullptr) { err = "verify: uninitialized QSA state"; return false; }
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (auto backing = strata::kernels::KvDiskRegistry::instance().find_session(&ss)) {
            if (backing->has_error()) {
                err = "verify: kv_disk failed (" + backing->last_error() + "); the window is discarded; restart the engine";
                return false;
            }
            bool rewound = false;
            if (!backing->prepare_decode_pos(pos0, qsa_shapes(g).page_size, rewound, err)) return false;
            if (rewound) {
                for (int64_t j = 0; j < ss.qsa_alloc; ++j)
                    strata::kernels::kv_stream_reset(ss.qsa_states[ss.qsa_ord0 + j].map, cs_);
            }
        }
    }
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    if (pos0 < 0 || pos0 > max_cells - T) { err = "verify: the window runs past the context"; return false; }
#if defined(STRATA_MIXED_SPLIT)
    MixedVerifyStep front_step(front_phase_);
    if (has_front()) {
        if (!front_.run || !front_.commit || !swift_mixed_verify_geometry(g) || T != 1 || batch_rec_ ||
            next_ != nullptr || lb_ < 2 || le_ != g.n_layers || lb_ >= le_ ||
            ss.layer_lo != lb_ || ss.layer_hi != le_ ||
            staged_ || prelaunched_ != 0 || hand_in_ == nullptr || hand_out_ != nullptr ||
            (hflag_in_h_ == nullptr) != (hflag_in_d_ == nullptr) || measure ||
            !(sampling_.greedy || sampling_.temperature <= 0.0f)) {
            err = "verify mixed split: requires paired callbacks and a serial Swift T=1 greedy tail";
            return false;
        }
        if (!front_step.begin(MixedVerifyPhase::Idle, err) ||
            !front_step.invoke([&] { return front_.run(T, tokens, pos0, err); }, "front run", err)) return false;
    }
#endif
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    // The QSA select variant for this window's context: dense identity, long-context, or normal.
    // Short-circuit on window span before probing env/device for dense QSA.
    const bool dense_qsa_now = lb_ == 0 && next_ == nullptr &&
                               qsa_dense_contiguous_window(pos0, T, cap_) &&
                               verify_dense_qsa_candidate();
    const int sel_variant_now = verify_select_variant(pos0, T, cap_, dense_qsa_now);
    sel_dense_ = sel_variant_now == 2;
    sel_long_ = sel_variant_now == 1;
    const bool alesha_active =
        ss.alesha_loop != nullptr && ss.alesha_loop->is_active() &&
        ss.alesha_gpu != nullptr && ss.alesha_gpu->base != nullptr &&
        lb_ == 0 && le_ == g.n_layers &&
        g.n_layers == strata::loop::alesha_v3::kNumLayers &&
        g.hc == strata::loop::alesha_v3::kNumStreams &&
        g.n_embd == strata::loop::alesha_v3::kHiddenDim;
    const int alesha_passes = alesha_active ? ss.alesha_loop->passes() : 1;
    const int64_t alesha_prelude = strata::loop::alesha_v3::kCoreStartLayer;
    const int64_t alesha_core_len = strata::loop::alesha_v3::kCoreNumLayers;
    const int64_t alesha_coda = strata::loop::alesha_v3::kNumLayers - strata::loop::alesha_v3::kCoreEndLayer;
    const int64_t layer_steps = alesha_active ? alesha_prelude + (int64_t) alesha_passes * alesha_core_len + alesha_coda
                                              : le_ - lb_;
    if (h_bal_ != nullptr && !verify_balance_fits(layer_steps, bal_ok_.size())) {
        err = "verify: STRATA_PCIE_BALANCE cannot fit repeated Alesha layer steps; disable PCIe balance";
        return false;
    }
    if (!capture(T, err) || !capture_commit(err)) return false;
    begin_head_replay(ar_off_ ? exec_nr_[sel_variant_now][T] : exec_[sel_variant_now][T]);
    static const bool threaded_launch = verify_env_starts_with_one("STRATA_VERIFY_ASYNC_LAUNCH");
    // The instrumented launch itself can wait for service. A split's helper
    // must not be joined before serving it, so in that mode use serial stages
    // with each stage's own HostGraphLaunch. Ordinary splits still overlap.
    const bool chain = !threaded_launch && chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        next_->sel_dense_ = sel_dense_;
        next_->sel_long_ = sel_long_;
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    auto& w5 = verify_wave5_state(this);
    const uint64_t w5_cycle_key = verify_wave5_cycle_key(pos0, T, tokens);
    const bool own_window_inputs = !pre && !staged_;
    if (own_window_inputs) {
        // Always stage when we own the window inputs: thread_local Verifier* reuse or
        // external buffer mutation can make meta_gate.should_stage() stale.
        stage_inputs(T, tokens, pos0);
        w5.meta_gate.mark_staged(w5_cycle_key);
    } else {
        w5.meta_gate.mark_staged(w5_cycle_key);
    }
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage();
    if (do_ple && T > kVerifyLongT) { err = "verify: PLE window exceeds kVerifyLongT"; return false; }
    uint32_t ple_rows[kVerifyLongT * PLE_N_HEADS];
    if (do_ple) {
        ss.ple.table->prefetch_verify_window(tokens, (size_t) T, ss.ple_prev, ss.ple.consts, ple_rows,
                                              PlePredecessors::Chained, []() { static const bool v = verify_env_flag_nonzero("STRATA_PLE_BATCH_PREFETCH"); return v; }());
        if (strata::core::is_mtp_expert_prefetch_enabled()) {
            static std::atomic<bool> logged_mtp_pf{false};
            if (!logged_mtp_pf.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: STRATA_MTP_EXPERT_PREFETCH=1 active (traffic_cap=%zu B)\n",
                             strata::core::mtp_prefetch_traffic_cap_bytes_from_env());
            }
        }
    }
    std::optional<HostGraphLaunch> launch_o;   // (not set when the previous stage launched this window already)
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = ar_off_ ? launched_nr_[sel_variant_now][T] : launched_[sel_variant_now][T];
    const int ple_flag_mode = (!pre && ar_on() && !test_stall) ? early_ple_flag_mode() : 0;
    if (ple_flag_mode == 1 || (ple_flag_mode == 2 && !graph_launched)) {
        if (do_ple) {
            // Already charged to ms_host by the full staging interval below.
            if (!gather_ple_window(ple_rows, T, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
        }
        verify_write_doorbell((volatile uint32_t*) h_flag_, 1);
        flag_raised = true;
    }
    static const bool probe_on = verify_env_flag_nonzero("STRATA_LAUNCH_PROBE");
    static std::atomic<int> probe_count{0};
    const int probe_idx = probe_on && !pre ? probe_count.fetch_add(1) : -1;
    const bool probe_this = probe_idx >= 0 && probe_idx < 12;
    Clock::time_point probe_t0{};
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
        // A blocking instrumented launch cannot also serve the graph's CPU doorbells.
        strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        // STRATA_LAUNCH_PROBE=1 (diagnostic, the first 12 windows): how long the launch call takes, whether the GPU has rung a layer
        // before the call returns, and what a call that has not returned looks like after 50 ms ... 10 s (STRIX-TDR).
        std::atomic<bool> probe_done{false};
        std::thread probe_th;
        struct ProbeJoin {
            std::atomic<bool>& done;
            std::thread& th;
            ~ProbeJoin() {
                done.store(true, std::memory_order_release);
                if (th.joinable()) th.join();
            }
        } probe_join{probe_done, probe_th};
        if (probe_this) {
            probe_t0 = Clock::now();
            size_t fm = 0, tm = 0;
            (void) cudaMemGetInfo(&fm, &tm);
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d pos=%lld: t=%.0f ms since start, %.0f MiB free, launching%s\n", probe_idx, T,
                         (long long) pos0, ms_since(probe_proc_t0()), (double) fm / 1048576.0, threaded_launch ? " (helper thread)" : "");
            probe_th = std::thread([this, &probe_done, probe_t0, probe_idx, T] {
                static const double marks[] = {50, 250, 500, 1000, 2000, 3000, 5000, 10000, 30000};
                size_t mi = 0;
                while (!probe_done.load(std::memory_order_acquire) && mi < sizeof marks / sizeof marks[0]) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (ms_since(probe_t0) < marks[mi]) continue;
                    std::fprintf(stderr,
                                 "strata tdr-probe: window %d T=%d: the launch call has not returned after %.0f ms; GPU rang %u, flags served %u A %u B %u\n",
                                 probe_idx, T, marks[mi], h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u,
                                 h_flagA_ ? *(volatile uint32_t*) h_flagA_ : 0u, h_flagB_ ? *(volatile uint32_t*) h_flagB_ : 0u);
                    ++mi;
                }
            });
        }
        static const bool reuse_launch_thread = verify_env_flag_nonzero("STRATA_VERIFY_REUSE_LAUNCH_THREAD");
        HostGraphLaunchWorker* reuse_worker = threaded_launch && reuse_launch_thread
            ? &launch_worker_ : nullptr;
        launch_o.emplace(ar_off_ ? exec_nr_[sel_variant_now][T] : exec_[sel_variant_now][T], cs_, device_, threaded_launch,
                         [this] { if (!released_.load()) (void) release_gpu_waits(5000); }, reuse_worker);
        const cudaError_t le = launch_o->status();
        if (probe_this) {
            probe_done.store(true, std::memory_order_release);
            probe_th.join();
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: launch call %s in %.2f ms; the GPU had rung %u layer(s) and the host served %u at the return\n",
                         probe_idx, T, threaded_launch ? "handed to the helper" : "returned", ms_since(probe_t0),
                         h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u);
        }
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        if (le != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
#if defined(_WIN32)
        (void) launch_o->query();
#endif
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        VerifyPrelaunchGate gate;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        void cancel() {
            if (next && !handed && gate.cancel() && !next->released_.load())
                (void) next->release_gpu_waits(5000);
        }
        ~NextLaunch() {
            cancel();
            if (th.joinable()) th.join();
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.gate, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t steps = layer_steps * G;
    if (ar_on() && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!gather_ple_window(ple_rows, T, err)) {
                if (packed_ple_window(T)) err += released_note(release_gpu_waits(5000));
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            verify_write_doorbell(flag, 1);
            ms_host += ms_since(tp);
        } else {
            verify_write_doorbell(flag, 1);
        }
    } else {
    const auto verify_timeout = verify_timeout_s();
    const bool strict_fence = verify_strict_fence();
    refresh_p2p_scatter_env();
    // G == 1 (all standard decode windows T <= 8): plan pointers and env state are invariant across layers.
    if (G == 1) set_plan_slot(0);
    ::strata::gfx1101::ext_wave5::DualEventStepGate w5_step_gate{};
    const bool w5_wg_barrier =
        ::strata::gfx1101::ext_wave5::in_place_shift_requires_wg_barrier(
            ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::kRdna3TreeThreads,
            ::strata::gfx1101::ext_wave5::kWaveSize);
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t step_idx = k / G;
        int64_t l = lb_ + step_idx;
        if (alesha_active) {
            const int64_t core_steps = (int64_t) alesha_passes * alesha_core_len;
            if (step_idx < alesha_prelude) l = step_idx;
            else if (step_idx < alesha_prelude + core_steps) l = alesha_prelude + (step_idx - alesha_prelude) % alesha_core_len;
            else l = strata::loop::alesha_v3::kCoreEndLayer + (step_idx - (alesha_prelude + core_steps));
        }
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        bool republished = false;
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = launch_o ? launch_o->query() : cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > verify_timeout) {
                // #5718: before declaring an unrecoverable timeout on an alive GPU delayed by memory reclaim or
                // WC/PCIe visibility, re-publish the already-served flags with a full fence and grant a 5 s grace.
                if (!republished && want > 1) {
                    republished = true;
                    // Wave s11p60: Fence/flush visibility without non-atomic read-modify-write clobber of concurrent copy-stream flags.
                    (void) want;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    strata_store_fence();
                    (void) cudaStreamQuery(cs_);
                    trace_ev("RETRY-PUBLISH", k, l, (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now - a).count());
                    continue;
                }
                if (now - a <= verify_timeout + std::chrono::seconds(5)) continue;
                // #267: the caller ends the engine; no spin kernel may outlive it
                if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
                    if (auto backing = strata::kernels::KvDiskRegistry::instance().find_session(ss_);
                        backing != nullptr && backing->has_error()) {
                        trace_ev("KV-DISK-ERR", k, l, 0);
                        const bool drained = release_gpu_waits(5000);
                        err = "verify: kv_disk failed (" + backing->last_error() + "); the window is discarded; restart the engine" + released_note(drained);
                        return false;
                    }
                }
                trace_ev("TIMEOUT", k, l, (int64_t) (launch_o ? launch_o->query() : cudaStreamQuery(cs_)));
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // the layer rang: the GPU's activations are read after it (a no-op on x86)
        const Clock::time_point b = Clock::now();
        if (probe_this && k == 0)
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: the first doorbell (layer %lld) seen %.2f ms after the launch began\n", probe_idx, T,
                         (long long) l, ms_since(probe_t0));
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (((size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0) ||
             ((size_t) l < adapt_gate_->peer_has.size() && adapt_gate_->peer_has[(size_t) l] != 0)) &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        if (G > 1) set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev((h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ == want) ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        verify_publish_store_fence(strict_fence || w5_wg_barrier);
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            if (bi < bal_ok_.size() && bi < bal_nc_.size() && bi < bal_np_.size()) {
                bal_ok_[bi] = (h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ == want);
                bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
                bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            }
            sink_.cpu_jobs = 0;
        }
        if (!sink_.device_hits_only && h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        double pool_ms = 0;
        if (k == 0 && do_ple) {
            // The storage wait is host staging, not expert throughput. Keep
            // it out of both ms_pool and the PCIe balancer's CPU fit.
            pool_ms = ms_since(b);
            const Clock::time_point tp = Clock::now();
            if (!gather_ple_window(ple_rows, T, err)) {
                if (packed_ple_window(T)) err += released_note(release_gpu_waits(5000));
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        const bool w5_continue_now =
            w5_step_gate.can_enqueue_continuing_immediately(true, (k + 1 == steps));
        if (!(test_stall && k + 1 == steps)) {
            if (w5_continue_now) strata_store_fence();
            verify_write_doorbell(flag, want);
        }
        w5_step_gate.advance();
        if (k != 0 || !do_ple) pool_ms = ms_since(b);
        if (h_bal_ != nullptr) {
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            if (bi < bal_p_.size()) bal_p_[bi] = pool_ms;
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += pool_ms;
    }
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    // Host service is complete on both paths. A successful overlapped
    // split must also disarm the launch guard before leaving this scope.
    const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
    if (launch_result != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
    if (!pre) {
        if (do_ple && ple_flag_mode != 0 && graph_launched) {
            static const bool trace_early = verify_env_eq_one("STRATA_AB_TRACE_EARLY_PLE");
            static std::atomic<bool> traced{false};
            if (trace_early && !traced.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "strata verify: Swift early PLE graph mode=%d\n", ple_flag_mode);
        }
        graph_launched = true;
    }
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) {
            const OnDevice back(device_);
            (void) verify_helper_sync_stream(cs_);
            if (copy_used_) {
                const cudaError_t cq = cudaStreamQuery(copy_);
                if (cq == cudaErrorNotReady) (void) cudaStreamSynchronize(copy_);
                else if (cq != cudaSuccess) (void) cudaGetLastError();
                copy_used_ = false;
            }
            return false;
        }
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        nl.handed = ok;
        if (!ok) nl.cancel();   // release downstream before any dependent sync
        const OnDevice back(device_);
        const cudaError_t se = verify_helper_sync_stream(cs_);
        if (copy_used_) {
            const cudaError_t cq = cudaStreamQuery(copy_);
            if (cq == cudaErrorNotReady) (void) cudaStreamSynchronize(copy_);
            else if (cq != cudaSuccess) (void) cudaGetLastError();
            copy_used_ = false;
        }
        if (!ok) return false;
        if (se != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);   // the chain is synced: every stage's taps are final
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    auto tail_submit = SampleTailSubmit::Deferred;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // The greedy and proposal paths do not inspect the sampler cache or
    // resolve any tail knob. Only the plain host-sampled path has a fence
    // to remove, and only if its graph already writes the actual logits.
    const bool enqueue_tail = [&] {
        if (!sampled || !head_sampling_ || measure || spec_q_ != nullptr || spec_nq_ != 0) return false;
        static const bool enabled = verify_env_eq_one("STRATA_VERIFY_SAMPLE_TAIL");
        return enabled && VerifySampleTailIn{
            lb_ == 0 && le_ == g.n_layers && next_ == nullptr && !pre && !batch_rec_ &&
                head_ && head_->loaded() && !head_->is_split(),
            head_logits_ != nullptr && !replay_heads_.pending() && !lm_head_lora_runtime().ready,
            true,
            !copy_used_ && !test_stall && !prof_on_ && !g_megakernel(),
        }.admit();
    }();
    const auto joined = join_verify_sample_tail(enqueue_tail, [&] {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        return try_enqueue_sample_tail(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
    }, [&] {
        trace_ev("SYNC", -1, -1, 0);
        return cudaStreamSynchronize(cs_);
    });
    const cudaError_t se = joined.fence;
    tail_submit = joined.sample;
#else
    trace_ev("SYNC", -1, -1, 0);
    const cudaError_t se = cudaStreamSynchronize(cs_);
#endif
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (auto backing = strata::kernels::KvDiskRegistry::instance().find_session(ss_);
            backing != nullptr && backing->has_error()) {
            (void) cudaGetLastError();
            err = "verify: kv_disk failed (" + backing->last_error() + "); the window is discarded; restart the engine";
            return false;
        }
    }
    if (se != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        // cs_ already waited on all uploaded flagB layers; fast-path query avoids a blocking sync when copy_ is idle.
        const cudaError_t cq = cudaStreamQuery(copy_);
        if (cq == cudaErrorNotReady) (void) cudaStreamSynchronize(copy_);
        else if (cq != cudaSuccess) (void) cudaGetLastError();
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        if (next_ != nullptr && !next_->run(T, tokens, pos0, pool, next_user_, out, err)) return false;
        // a layer split's first stage owns STRATA_TAP_FILE: it writes once the rest of the chain has run
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    if (tail_submit == SampleTailSubmit::Failed) {
        err = "verify: queued head sampling failed";
        return false;
    }
    if (tail_submit == SampleTailSubmit::Queued) {
        static const bool trace = verify_env_eq_one("STRATA_VERIFY_SAMPLE_TAIL_TRACE");
        static std::atomic<bool> reported{false};
        if (trace && !reported.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata verify: same-stream sampled tail joined in one fence\n");
    }
    bool lora_applied = false;
    if (lm_head_lora_runtime().ready) {
        if (!ensure_full_logits(err)) return false;
        if (!lm_head_lora_apply_device(lm_head_lora_runtime(), head_mixed_, head_logits_, T,
                                       g.n_embd, n_vocab_, cs_, lora_applied, err))
            return false;
    }
    struct SpecQGuard {
        const int32_t*& q;
        int& nq;
        ~SpecQGuard() { q = nullptr; nq = 0; }
    } spec_q_guard_{spec_q_, spec_nq_};
    const int32_t* const saved_spec_q = spec_q_;
    const int saved_spec_nq = spec_nq_;
    if (tail_submit == SampleTailSubmit::Deferred && head_sampling_ &&
        (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || lora_applied)) {
        verify_wave5_presize_post_verify_pool(w5, max_t_, n_vocab_, sampled, sampling_.top_k > 0);
        const auto w5_mcta = ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::compute(
            1u,
            static_cast<uint32_t>(T),
            static_cast<uint32_t>(n_vocab_),
            ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::kRdna3TreeThreads);
        if (w5_mcta.enabled) {
            const size_t w5_scratch_floats =
                ::strata::gfx1101::ext_wave5::ceil_div_sz(w5_mcta.static_scratch_bytes(1u), sizeof(float));
            auto& buf = verify_scratch_logits_vec();
            if (buf.capacity() < w5_scratch_floats) buf.reserve(w5_scratch_floats);
        }
        if (!ensure_full_logits(err)) return false;
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        bool reused_drafts = false;
        if (sampled && (measure || (spec_q_ != nullptr && spec_nq_ > 0 && T > 1)) && T <= kVerifyMaxT) {
            // record_window copied this call's m_tok_ into tok_ before the
            // embedding gather. That buffer has no writers until the next
            // verify window, and the sampler's draft slice excludes the root.
            // Do not borrow a split/prelaunched/batch window's token staging.
            static const bool reuse_ids = verify_env_eq_one("STRATA_VERIFY_PROPOSAL_REUSE_IDS");
            const int32_t* device_window =
                reuse_ids && own_window_inputs && lb_ == 0 && le_ == g.n_layers && next_ == nullptr && !batch_rec_
                    ? tok_ : nullptr;
            const int nq = measure ? spec_nq_ : (std::min)(spec_nq_, T - 1);
            const auto inputs = stage_verify_proposal_inputs<kVerifyMaxT>(T, nq, tokens, device_window, spec_q_, [&] {
                if (d_spec_ == nullptr &&
                    cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + kSpecQStride) * sizeof(int32_t)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    d_spec_ = nullptr;
                }
                return d_spec_;
            }, [&](int32_t* dst, const int32_t* src, size_t entries) {
                if (entries == 0) return true;
                if (dst == nullptr || src == nullptr) return false;
                if (cudaMemcpyAsync(dst, src, entries * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                return true;
            });
            if (inputs.ready)
                judged = measure
                    ? sample_tokens_proposal(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                             inputs.drafts, inputs.q, nq, m_out_, cs_)
                    : sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                         inputs.drafts, inputs.q, nq, m_out_, cs_);
            reused_drafts = judged && device_window && T > 1;
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (measure && !judged) {
            (void) verify_helper_sync_stream(cs_);
            err = "verify: proposal sampler unavailable or allocation/copy/launch failed";
            return false;
        }
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (verify_helper_sync_stream(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
        if (reused_drafts) {
            static const bool trace = verify_env_eq_one("STRATA_VERIFY_PROPOSAL_REUSE_IDS_TRACE");
            static std::atomic<bool> reported{false};
            if (trace && !reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "strata verify: proposal reused staged draft IDs without reupload\n");
        }
    }
    if (measure) {
        for (int t = 0; t < T; ++t)
            if (((volatile int32_t*) h_out_)[t] == strata::core::proposal::kProposalSamplerErrorToken) {
                err = "verify: invalid proposal candidate or zero NULL residual";
                return false;
            }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    note_nonfinite(T, nullptr);
    if (mtp_distill::capture_path() && mtp_distill::capture().pending()) {
        // Row 0 predicts the draft immediately after this window's anchor.
        // Record rejected proposals too; never train on a rejected prefix.
        auto& c = mtp_distill::capture();
        if (batch_rec_ || !tokens || !head_logits_ || c.target.size() != size_t(n_vocab_) ||
            !head_ || head_->is_split()) {
            err = "mtp distill: expected a serial, single-device verifier";
            return false;
        }
        if (!copy_logits(0, c.target.data())) { err = "mtp distill: teacher copy failed"; return false; }
        if (!c.commit(pos0, tokens[0], err)) return false;
    }
    // STRATA_LOGITS_DUMP=<path> (debug tap, off by default): the window's logits as the sampler saw them, written
    // AFTER the window (the stream is synchronised above and the graph capture is over, so a plain copy is legal -
    // the same place STRATA_DBG_NAN copies from).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is
    // the window's first position (the last prompt token of a prefill), which is what a KL comparison wants.
    static const char* const logits_path = std::getenv("STRATA_LOGITS_DUMP");
    static const char* const range = std::getenv("STRATA_LOGITS_DUMP_RANGE");
    if (logits_path != nullptr && logits_path[0] != '\0') {
        if (range != nullptr) {
            bool captured = false;
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            // Ranged SLOG is a fresh, one-stage, native Swift greedy debug
            // replay, not a profiler and not a sampling-law test.
            const auto interval = sparse_quality_dump::Range::parse(range);
            static const bool native_swift = [&] {
                cudaDeviceProp props{};
                if (cudaGetDeviceProperties(&props, device_) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                return strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101") &&
                       strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g);
            }();
            if (interval.valid() && native_swift && !batch_rec_ && !measure &&
                (sampling_.greedy || sampling_.temperature <= 0.0f) &&
                lb_ == 0 && le_ == g.n_layers && next_ == nullptr && head_ && head_->loaded() &&
                head_->type() == 14 && !head_->is_split() && !head_->on_host() && head_logits_ != nullptr) {
                static std::mutex mutex;
                const std::lock_guard<std::mutex> lock(mutex);
                static std::FILE* lf = std::fopen(logits_path, "wb");
                static sparse_quality_dump::Writer writer(interval);
                captured = writer.append(lf, pos0, T, n_vocab_, [&](float* dst, int first, int count) {
                    std::string copy_error;
                    return read_logits_host(dst, first, count, copy_error);
                });
            }
#endif
            if (!captured) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "strata verify: STRATA_LOGITS_DUMP_RANGE capture failed\n");
            }
        } else {
            static std::mutex mutex;
            const std::lock_guard<std::mutex> lock(mutex);
            static std::FILE* lf = std::fopen(logits_path, "wb");
            static int32_t lrec = 0;
            if (lf != nullptr && head_logits_ != nullptr && T > 0 && n_vocab_ > 0 &&
                (size_t) T <= (std::numeric_limits<size_t>::max)() / (size_t) n_vocab_) {
                const size_t n_elems = (size_t) T * (size_t) n_vocab_;
                float* const h = verify_scratch_logits_buf(n_elems);
                std::string copy_error;
                if (read_logits_host(h, 0, T, copy_error)) {
                    const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
                    const int64_t hpos = pos0;
                    const bool w_ok = std::fwrite(hdr, sizeof hdr, 1, lf) == 1 &&
                                      std::fwrite(&hpos, sizeof hpos, 1, lf) == 1 &&
                                      std::fwrite(h, sizeof(float), n_elems, lf) == n_elems &&
                                      std::fflush(lf) == 0;
                    if (!w_ok) {
                        static bool w_said = false;
                        if (!w_said) {
                            w_said = true;
                            std::fprintf(stderr, "strata verify: STRATA_LOGITS_DUMP write failed\n");
                        }
                    }
                } else {
                    static bool said = false;
                    if (!said) {
                        said = true;
                        std::fprintf(stderr, "strata verify: STRATA_LOGITS_DUMP copy failed: %s\n", copy_error.c_str());
                    }
                }
            }
        }
    }
    static const bool kDbgNan = ::strata::platform::env_bool("STRATA_DBG_NAN", false);
    if (kDbgNan) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported && head_logits_ != nullptr && T > 0 && n_vocab_ > 0 &&
            (size_t) T <= (std::numeric_limits<size_t>::max)() / (size_t) n_vocab_) {
            float* const h = verify_scratch_logits_buf((size_t) T * (size_t) n_vocab_);
            std::string copy_error;
            if (read_logits_host(h, 0, T, copy_error))
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (megakernel_stall_take()) {
        megakernel_off();
#if defined(STRATA_MIXED_SPLIT)
        if (front_step.active()) {
            err = "verify mixed split: cannot retry after the front stage ran; restart both stages";
            return false;
        }
#endif
        spec_q_ = saved_spec_q;
        spec_nq_ = saved_spec_nq;
        return run(T, tokens, pos0, pool, user, out, err);
    }
    ++windows;
    progress_at("decode");
    progress_beat();
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    if (strata::core::sota_verify_hook_active()) {
        strata::core::SotaVerifyStepInput sota_in{};
        sota_in.window_t = (T > 0) ? static_cast<uint32_t>(T) : 1u;
        sota_in.pos0 = pos0;
        const int64_t sota_rem_cells =
            (pos0 >= 0 && T >= 0 && max_cells > pos0 && (max_cells - pos0) > T)
                ? (max_cells - pos0 - T)
                : 0;
        sota_in.kv_free_slots = static_cast<uint32_t>(
            (std::min)(sota_rem_cells, static_cast<int64_t>((std::numeric_limits<uint32_t>::max)())));
        const auto sota_plan = strata::core::sota_verify_compute_step_plan(sota_in);
        const uint32_t mlc_auto_k = strata::core::ext_sched::mlc_auto_spec_draft_len(1u);
        (void)mlc_auto_k;
        strata::core::sota_verify_emit_telemetry_once("verify", &sota_plan);
    }
#endif
    // Only a successfully completed replay counts. Captured but unused
    // variants, errors and the recursive megakernel retry above do not.
    if (!pre) {
        if (swift_compact_positions_) {
            static std::atomic<bool> noted{false};
            if (!noted.load(std::memory_order_relaxed) && !noted.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "strata verify: Swift compact input packet replayed (rows=%d)\n", T);
        }
        if (replay_heads_.omitted_qsa_tail()) {
            static std::atomic<bool> noted{false};
            if (!noted.load(std::memory_order_relaxed) && !noted.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "strata verify: Swift T=1 self-commit omitted 10 QSA tail copies\n");
        }
        report_qsa_page_wave(T);
        report_qsa_wide_masks(T);
        // A built screen or a captured but unused graph does not prove it ran.
        // T>6 or a mixed chunked fallback cannot claim the complete head.
        auto screen = replay_heads_.screen();
        if (screen && !replay_heads_.pending()) screen = kHeadScreenProbeFallback;
        if (screen && screen <= kHeadScreenProbeFallback && T >= 1 && T <= strata::kernels::kVerifyLongT) {
            static std::atomic<bool> logged[kHeadScreenProbeFallback][strata::kernels::kVerifyLongT]{};
            auto& seen = logged[screen - 1][T - 1];
            if (!seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed)) {
                const int bits = screen - 1;
                if (screen == kHeadScreenProbeFallback)
                    std::fprintf(stderr, "strata verify: head screen mode=unobserved T=%d\n", T);
                else
                    std::fprintf(stderr, "strata verify: head screen corrected=1 T=%d K=%d wave_rescore=%d wave_pick=%d%s%s\n",
                                 T, bits & 4 ? 512 : 256, (bits >> 1) & 1, bits & 1, bits & 8 ? " x_cache=1" : "",
                                 (bits >> 4) == 3 ? " swift_route=3" : bits & 32 ? " swift_route=2" :
                                 bits & 16 ? " swift_route=1" : "");
            }
        }
    }
    // Compact storage omits every canonical Up. A completed multi-row
    // replay therefore certifies the planar reader (fused or split), not
    // simply a requested switch or an unused graph capture.
    if (!pre && T > 1 && T <= strata::kernels::kFusedGrMaxT && wt_->report().hc_compact_up_elements) {
        static std::atomic<bool> logged[strata::kernels::kFusedGrMaxT]{};
        auto& seen = logged[T - 1];
        if (!seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata HC MTP compact Q8: completed gfx1101 T=%d\n", T);
    }
    if (const auto wide = replay_heads_.wide_head();
        !pre && wide != strata::kernels::q6_head_reduce::WideRoute::other && T >= 1 && T <= 3) {
        const int mode = int(wide) - 1;
        static std::atomic<bool> logged[3][4]{};
        auto& noted = logged[T - 1][mode];
        if (!noted.load(std::memory_order_relaxed) && !noted.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata Q6 head wide: mode=%d rows=248320 T=%d\n", mode, T);
    }
    if (!pre && T <= 3 && replay_heads_.folded()) {
        static std::atomic<bool> logged[3] = {false, false, false};
        auto& noted = logged[T - 1];
        if (!noted.load(std::memory_order_relaxed) && !noted.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata HC fold %s: gfx1101 2048x256 T=%d layers=40 halves=80\n",
                         T == 1 ? "once" : "multi", T);
        if (replay_heads_.input_once()) {
            static std::atomic<bool> staged[3] = {false, false, false};
            auto& seen = staged[T - 1];
            if (!seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "strata HC input once: gfx1101 2048x256 T=%d layers=40 halves=80\n", T);
            const auto routes = replay_heads_.input_routes();
            if (routes & strata::kernels::HcInputStage::kDownPair) {
                static std::atomic<bool> noted_pair{false};
                if (!noted_pair.load(std::memory_order_relaxed) && !noted_pair.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "strata HC input down pair: gfx1101 2048x256 T=1 layers=40 halves=80\n");
            }
            if (routes & strata::kernels::HcInputStage::kExactDown) {
                static std::atomic<bool> noted_q8_down{false};
                if (!noted_q8_down.load(std::memory_order_relaxed) && !noted_q8_down.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "strata HC input Down Q8: gfx1101 2048x256 T=1 layers=40 halves=80\n");
            }
            if (routes & strata::kernels::HcInputStage::kLocalQ8) {
                static std::atomic<bool> noted_q8[3] = {false, false, false};
                auto& marker = noted_q8[T - 1];
                if (!marker.load(std::memory_order_relaxed) && !marker.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "strata HC input local Q8: gfx1101 2048x256 T=%d layers=40 halves=80\n", T);
            }
        }
    }
#if defined(STRATA_MIXED_SPLIT)
    front_step.finish(MixedVerifyPhase::Ready);
#endif
    return true;
}

void Verifier::report_qsa_page_wave(int T) const {
    const auto route = replay_heads_.page_wave();
    if (route < 1 || route > kQsaPageWaveProbeFallback || T < 1 || T > 3) return;
    static std::atomic<bool> noted[kQsaPageWaveProbeFallback][3]{};
    auto& seen = noted[route - 1][T - 1];
    if (seen.load(std::memory_order_relaxed) || seen.exchange(true, std::memory_order_relaxed)) return;
    if (route == kQsaPageWaveProbeFallback)
        std::fprintf(stderr, "strata verify: QSA page Wave32 mode=unobserved rows=%d layers=0\n", T);
    else
        std::fprintf(stderr, "strata verify: QSA page Wave32 mode=%d dense=%d rows=%d layers=10\n",
                     (route - 1) & 1, (route - 1) >> 1, T);
}

void Verifier::report_qsa_wide_masks(int T) const {
    const auto route = replay_heads_.wide_masks();
    if (route < 1 || route > kQsaWideMasksProbeFallback || T < 1 || T > 3) return;
    static std::atomic<bool> noted[kQsaWideMasksProbeFallback][3]{};
    auto& seen = noted[route - 1][T - 1];
    if (seen.load(std::memory_order_relaxed) || seen.exchange(true, std::memory_order_relaxed)) return;
    if (route == kQsaWideMasksProbeFallback)
        std::fprintf(stderr, "strata verify: QSA wide masks mode=unobserved rows=%d layers=0 pitch=%lld\n", T,
                     (long long) max_blocks_);
    else
        std::fprintf(stderr, "strata verify: QSA wide masks mode=%d rows=%d layers=10 pitch=%lld\n", route - 1, T,
                     (long long) max_blocks_);
}

[[maybe_unused]] inline size_t verify_dual_suffix_propose_tail(
    const ::strata::spec::DualOrderSuffixDrafter& drafter,
    const int32_t* mtp_tail,
    size_t mtp_len,
    int32_t* out_ext,
    size_t max_ext,
    ::strata::spec::DualOrderSuffixDrafter::MatchMeta* out_meta = nullptr) {
    static_assert(::strata::spec::DualOrderSuffixDrafter::kShortOrder == 3u);
    static_assert(::strata::spec::DualOrderSuffixDrafter::kLongOrder == 8u);
    return drafter.propose_after(mtp_tail, mtp_len, out_ext, max_ext, out_meta);
}

#include "verify_runtime.inl"
#include "verify_batch_capture.inl"
#include "verify_batch_run.inl"
#include "verify_pipelined.inl"
}  // namespace strata::core
