// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/prefill_debug_tail.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/prefill/lm_walk_rule.hpp"
#include "strata/prefill/lm_hc_up_views.hpp"
#include "strata/prefill/lm_qsa_steps.hpp"
#include "strata/prefill/lm_residual_slots.hpp"
#include "strata/prefill/swift_lm_router_handoff.hpp"
#include "strata/prefill/swift_lm_qsa.hpp"
#include "strata/prefill/projection_label.hpp"
#include "strata/prefill/swift_embedding.hpp"
#include "strata/prefill/mixed_prefill_handoff.hpp"
#include "strata/prefill/copy_events.hpp"
#include "strata/prefill/peer_groups.hpp"
#include "strata/prefill/paged_kv.hpp"
#include "strata/prefill/qsa_score_slab.hpp"
#include "strata/prefill/qsa_terminal_state.hpp"
#include "strata/kernels/ple_ngram_reuse.hpp"
#include "strata/prefill/timer_marks.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/prefill/staged_group_rule.hpp"
#include "strata/prefill/staged_fo_rule.hpp"
#include "strata/prefill/plain_floor_rule.hpp"
#include "strata/prefill/share_own_rule.hpp"
#include "strata/prefill/fp16_rows_rule.hpp"
#include "strata/prefill/dense_mmq_notice.hpp"
#include "strata/prefill/own_only_line.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/prefill/stream_floor_rule.hpp"
#include "strata/prefill/switch_point_rule.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/quant/types.hpp"
#include "strata/prefill/fewrows.hpp"
#include "strata/prefill/gp100_prompt_default.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif
#include "strata/prefill/warm_policy.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/kfd_quiet.hpp"   // LOAD: the first prompt's buffers at init (integrated gfx11, Linux HIP)
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "mmq_resident_sort.hpp"
#include "prefill_env_config.hpp"
#include "wmma_gemm.h"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/platform/aux_cpus.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple_q8_groups.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/swift_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_ws.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/prefill/i8_group.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/prefill/moe_fp8_mxf_tc.hpp"
#include "strata/prefill/routed_stream.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/sm120_series.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/core/sota_prefill_hook.hpp"
#endif

namespace strata::kernels {   // the P100 class rule's entry point (iq_kernels.cu; Metal: stubs_i8.cpp); declared here so that no kernel object's header changes
bool native_expert_i8_floor_gated() noexcept;   // true: the unset int8 default gives way to the FP16 path from stream_all_min() tokens up (Tesla P100, build without MMQ)
}  // namespace strata::kernels

namespace {
// STRATA_PLE_BATCH for the prompt path: the user's variable wins; unset, it is on except for an engine built with CUDA 12.8 on a compute capability 12.0 card
// (sm120_series.hpp ple_batch_default), which says so once.
bool ple_batch_enabled() {
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    constexpr int kRt = CUDART_VERSION;
    constexpr bool kHip = false;
#else
    constexpr int kRt = 0;
    constexpr bool kHip = true;
#endif
    const char* env = std::getenv("STRATA_PLE_BATCH");
    int dev = 0, major = 0, minor = 0;
    if constexpr (!kHip) {
        if (env == nullptr) {
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                major = 0;
                minor = 0;
            }
            (void) cudaGetLastError();
        }
    }
    const bool on = strata::ple_batch_resolve(env, kRt, kHip, major, minor);
    static std::atomic<bool> said{false};
    if (!on && env == nullptr && !said.exchange(true))
        std::fprintf(stderr, "strata prefill: the batched PLE post-ops are off by default here: this engine was built with CUDA 12.8, whose build faults in the prompt path on a "
                             "compute capability 12.0 card (issues #220, #224). Use an engine built with CUDA 13.0 or newer; STRATA_PLE_BATCH=1 turns it on anyway.\n");
    return on;
}
}  // namespace
#include "strata/core/defaults_026.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_metadata.hpp"
#include "strata/prefill/kva.hpp"   // STRATA_KVA: the optional approximate-prefill plan (research, off by default)

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if !defined(STRATA_PREFILL_MMQ) && !defined(STRATA_PREFILL_FUSED)
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.  (P4-SPLIT: a build with
// Strata's own prompt kernels but no MMQ, -DSTRATA_MMQ=OFF, has the real helpers and src/prefill/mmq_absent.cpp instead.)
#include "strata/core/geometry.hpp"

namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {}
bool fp4_activations(int) { return false; }
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*, size_t,
                         void*, size_t) { return false; }
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
bool swiglu_quant_ok(int) { return false; }
void swiglu_quant(const float*, void*, int64_t, bool, void*) {}
void swiglu_scaled(const float*, float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void down_row_scales(float*, const int32_t*, int, const float*, int64_t, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
int direct_mode() { return 0; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) {}
}  // namespace strata::prefill::mmq
#endif
#ifndef STRATA_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace strata::prefill::fused {
bool built() { return false; }
bool gfx12_iq2s_default() { return false; }   // AMD-Q: a HIP build without the fused kernels (STRATA_PREFILL_MMQ off) still links prefill.cpp's share-limit call
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
bool group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) { return false; }
void group_bounds(const int32_t*, int, void*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
bool native_wide() { return false; }
#if !defined(STRATA_GPU_METAL)   // (the Metal engine has its own want_dm_f16: metal/src/engine/stubs_prompt_f16.cpp)
void want_dm_f16(bool) {}   // STRATA_PF_DM16: prefill.cpp calls these; moe_fused_iq.cu is not built here
#endif
bool dm_f16_used() { return false; }
void experts_native(const WideBatch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
void set_down_rotation(bool, const float*) {}
bool p1a_wanted() { return false; }
void p1a_input(const void*, size_t) {}
bool p1a_used() { return false; }
bool p1a_takes_pair(int, int) { return false; }
bool h11p_wanted() { return false; }
bool h11p_takes_pair(int, int) { return false; }
void hadamard128_rows(float*, int64_t, int64_t, const float*, void*) {}
}  // namespace strata::prefill::fused
namespace strata::prefill::fp4_tc {
bool built() { return false; }
bool available() { return false; }
bool wanted() { return false; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void experts(const strata::prefill::fused::Batch&, const strata::prefill::fused::NativeGeom&, int, int64_t, const void*,
             const void*, const int32_t*, void*, float*, void*) {}
}  // namespace strata::prefill::fp4_tc
#endif
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
// P4-SPLIT: built with Strata's own prompt kernels and without llama.cpp's MMQ (-DSTRATA_MMQ=OFF, or HIP without STRATA_PREFILL_MMQ)
#define STRATA_PF_OWN_ONLY 1
namespace {
// Such an engine takes Strata's fused kernels wherever they exist for the card and the layer's formats, so the opt-in switches of those
// kernels are on by default here (a switch the user set, either value, is kept); every other layer takes the FP16 path.  Set before main(),
// so the first reader of each (the engine's start-up rules, the kernels' own static reads) sees it.  Listed once in the prompt path's line.
// (the list lives in own_only_switches.hpp: the start-up rules of generate.cpp ask it which names the build set and which the user did)
std::vector<std::string>& own_only_switches() { return strata::prefill::own_only_recorded(); }
const bool g_own_only_defaults = [] {
    strata::prefill::own_only_build_flag() = true;      // (the engine's start-up rules ask own_only_build(): a build without MMQ has no MMQ kernels to go back to)
    strata::kernels::native_expert_i8_set_mmq_free();   // the int8 expert kernels are the default prompt-expert kernels here (i8_expert_rule.hpp, i8_switch_effective)
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // (gfx12 only: every one of these is read behind the device's own gfx12 check, moe_fused_iq.cu q8d_hip_requested .. q6k_hip_requested, so a gfx11
    // card keeps the rules it has: its layers of those formats take the FP16 path here as before)
    constexpr bool kHipList = true;   // (include/strata/prefill/own_only_switches.hpp)
#else
    // (STRATA_PF_FUSED_Q2N, the native Q2_0 pack's Q2_0 / Q2_0 layers, is in the list: the kernel reads it behind its own sm_80 check, so a card below sm_80 is unchanged,
    // and =0 takes it back; the reasons and the numbers are in own_only_switches.hpp)
    constexpr bool kHipList = false;
#endif
    // a name that is already in the environment is the user's and is not recorded (the engine's rules read the record: own_only_user_named)
    strata::prefill::own_only_apply_defaults(
        kHipList, [](const char* k) { return std::getenv(k); },
        [](const char* k) {
#if defined(_WIN32)
            _putenv_s(k, "1");
#else
            setenv(k, "1", 0);
#endif
        },
        own_only_switches());
    return true;
}();
}  // namespace
#endif
namespace {
// own_only_line.hpp peer_keeps_mmq: this engine has no MMQ, so --peer-device's prompt share is always declined (set_peer) and the walk keeps its own kernels.
// Here and not in the header: STRATA_PF_OWN_ONLY is defined above, after the header was included.
#if defined(STRATA_PF_OWN_ONLY)
constexpr bool kPfOwnOnlyBuild = true;
#else
constexpr bool kPfOwnOnlyBuild = false;
#endif
}  // namespace
#ifndef STRATA_PREFILL_WS
// the weight-stationary experts (moe_ws.hpp) are in the CUDA STRATA_EXPERIMENTAL_SM60 build only
namespace strata::prefill::ws {
int mode() { return 0; }
bool supported(int, int) { return false; }
bool faster(int, double) { return false; }
size_t chunks(const int32_t*, size_t, const int32_t*, const int32_t*, Chunk*) { return 0; }
bool gate_up(const Layer&, void*) { return false; }
void down(const Layer&, void*) {}
}  // namespace strata::prefill::ws
#endif

#if defined(STRATA_GPU_METAL)
#include <functional>
// The Metal backend reads a prompt through its decode window (metal/src/engine/window.cpp): init keeps the chunk, run
// hands over, draft_kv declines (the MTP hook reads the window's rows itself).
namespace strata::metal_engine {
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err);
bool prompt_taps(const std::vector<int>& layers, int64_t first_pos, const std::function<bool(const float*, int64_t, int64_t, std::string&)>& cb, std::string& err);   // dflash2.inc
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace {
// T4-4 PLE env flags: dynamically read via prefill_env_config.hpp (zero static caching, clean =0/false parsing).
// On HIP, STRATA_PLE_COPY_STREAM_GENERIC and STRATA_PLE_PREISSUE default ON for pinned double-buffered async PLE Q8_0
// upload overlap across multi-chunk prefills with zero fallback to IQ4_NL compact (STRATA_PLE_COMPACT stays default OFF).
bool ple_compact_on() { return strata::prefill::env_cfg::ple_compact_on(); }
bool ple_copy_stream_on() { return strata::prefill::env_cfg::ple_copy_stream_on(); }
bool ple_copy_stream_generic_on() { return strata::prefill::env_cfg::ple_copy_stream_generic_on(); }
bool ple_preissue_on() { return strata::prefill::env_cfg::ple_preissue_on(); }
int64_t ple_warm_chunk() { return strata::prefill::env_cfg::ple_warm_chunk(); }
}  // namespace
namespace strata::prefill {
#include "prefill_policy.inl"
#include "prefill_ring_alloc.inl"
#include "prefill_copy.inl"
#include "prefill_staging.inl"
#include "prefill_plan.inl"
#include "prefill_init.inl"
#include "prefill_peer_share.inl"
#include "prefill_helpers.inl"
#include "prefill_run.inl"
#include "prefill_lm_prep.inl"
#include "prefill_lm_run.inl"
}  // namespace strata::prefill

