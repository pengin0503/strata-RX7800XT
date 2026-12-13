// src/qwen35/q36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/q36_prompt_route.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/core/volta_forever.hpp"
#include "strata/prefill/moe_fused_q36.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/context_fit.hpp"
#include "strata/qwen35/engine.hpp"
#include "strata/qwen35/sampling.hpp"
#include "strata/qwen35/expert_info.hpp"
#include "strata/qwen35/hybrid_fit.hpp"
#include "q36_kernels.cuh"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;
namespace PF = strata::prefill::fused;          // the grouping and the int8 sizes (shape-free)
namespace FQ = strata::prefill::fused_q36;      // the fused kernels for Qwen3.6's shape (CUDA)

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-q36: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kThreads = 256;
// ---- --kv: the width of the K / V cache.  fp32 is the engine's own (the default, byte-identical); fp16 halves it;
// fp8 (int8) quarters it with one float scale per (KV head, cell); fp4 (q4_0) gives 4-bit values in 32-value blocks
// with one fp16 scale each.  The width is fixed at the first allocation, so it is a start-time decision.
//
// fp4 is 4-bit codes AFTER a 256-point Hadamard rotation, always - there is no unrotated fp4 to select.  Unrotated,
// one outlier K channel sets its 32-value block's scale and the other 31 values round to zero, which this model's
// K channels make a correctness problem rather than a rounding one.  The rotation spreads a head's outliers over
// all 256 dimensions before the codes are rounded.  It is orthonormal, so norms and dot products are unchanged:
// <Hq, Hk> = <q, k>, and the output, a mix of rotated V, is rotated back with the same transform.
enum KvMode { KV_FP32 = 0, KV_FP16 = 1, KV_INT8 = 2, KV_Q4 = 3 };
inline const char* kv_name(int m) {
    return m == KV_FP32 ? "fp32" : m == KV_FP16 ? "fp16" : m == KV_INT8 ? "fp8 (int8)" : "fp4 (q4_0, rotated)";
}
/// Bytes of one KV head's row (one cell) of K or V: 32 / 16 / 8 bits, or 4 bits packed two to a byte.
inline size_t kv_row_bytes(size_t head_dim, int m) {
    return m == KV_FP32 ? head_dim * 4 : m == KV_FP16 ? head_dim * 2 : m == KV_INT8 ? head_dim : head_dim / 2;
}
/// The extra scale bytes of that row: int8 one float per cell, q4 one fp16 per 32 values, else none.
inline size_t kv_scale_bytes(size_t head_dim, int m) {
    return m == KV_INT8 ? 4 : m == KV_Q4 ? (head_dim / 32) * 2 : 0;
}
/// K and V of every attention layer, per token: the number the sizing and the start line both use.
inline size_t kv_tok_bytes(size_t n_head_kv, size_t head_dim, size_t n_attn, int m) {
    return n_head_kv * (kv_row_bytes(head_dim, m) + kv_scale_bytes(head_dim, m)) * 2 * n_attn;
}
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)


// ---- RDNA3 / Wave32 DPP warp-reduction & pair-exchange helpers (CUDA & Wave64 exact fallback)
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kQ36WarpMask = 0xffffffffull;
#else
constexpr unsigned int kQ36WarpMask = 0xffffffffu;
#endif

__device__ __forceinline__ float q36_warp_sum_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
    return v;
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(kQ36WarpMask, v, m);
    return v;
#endif
}

__device__ __forceinline__ float q36_warp_max_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false)));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kQ36WarpMask, v, off));
    return v;
#endif
}

// Even-lane pair fetch: returns lane+1 for every even lane (lane ^ 1 == lane + 1 within each 16-lane row).
__device__ __forceinline__ int q36_warp_pair_hi_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __builtin_amdgcn_mov_dpp(v, 0x161, 0xF, 0xF, false);
#else
    return __shfl_down_sync(kQ36WarpMask, v, 1);
#endif
}

// Coalesced kernarg-packet scalar/metadata init kernels (eliminates per-step host-device syncs & tiny H2D DMAs)
struct Q36Tok8 { int32_t v[8]; };
struct Q36RowMeta8 {
    int32_t tok[8], rcell[8], rslot[8], rdelta[8], gslot[8], grow0[8], gcnt[8];
};

__global__ void __launch_bounds__(1) k_q36_set_tok_pos(int32_t* __restrict__ tok, int32_t* __restrict__ pos0, int32_t t, int32_t p) {
    if (threadIdx.x == 0) { *tok = t; *pos0 = p; }
}

__global__ void __launch_bounds__(1) k_q36_set_pos(int32_t* __restrict__ pos0, int32_t* __restrict__ pos0_m, int32_t p) {
    if (threadIdx.x == 0) { *pos0 = p; if (pos0_m) *pos0_m = p; }
}

__global__ void __launch_bounds__(32) k_q36_set_tok_vec(int32_t* __restrict__ tok, int32_t* __restrict__ pos0, Q36Tok8 tv, int T, int32_t p) {
    const int i = threadIdx.x;
    if (i < T) tok[i] = tv.v[i];
    if (i == 0 && pos0) *pos0 = p;
}

__global__ void __launch_bounds__(32) k_q36_set_rows(
    int32_t* __restrict__ tok, int32_t* __restrict__ d_rcell, int32_t* __restrict__ d_rslot, int32_t* __restrict__ d_rdelta,
    int32_t* __restrict__ d_gslot, int32_t* __restrict__ d_grow0, int32_t* __restrict__ d_gcnt,
    Q36RowMeta8 meta, int T, int G) {
    const int i = threadIdx.x;
    if (i < T) {
        tok[i] = meta.tok[i];
        d_rcell[i] = meta.rcell[i];
        d_rslot[i] = meta.rslot[i];
        d_rdelta[i] = meta.rdelta[i];
    }
    if (i < G) {
        d_gslot[i] = meta.gslot[i];
        d_grow0[i] = meta.grow0[i];
        d_gcnt[i] = meta.gcnt[i];
    }
}

__global__ void __launch_bounds__(32) k_q36_set_mtp_rows(
    int32_t* __restrict__ tok_m, int32_t* __restrict__ d_rcell, int32_t* __restrict__ d_rslot, int32_t* __restrict__ d_rdelta,
    Q36RowMeta8 meta, int T) {
    const int i = threadIdx.x;
    if (i < T) {
        tok_m[i] = meta.tok[i];
        d_rcell[i] = meta.rcell[i];
        d_rslot[i] = meta.rslot[i];
        d_rdelta[i] = meta.rdelta[i];
    }
}

__global__ void __launch_bounds__(32) k_q36_set_gcnt(int32_t* __restrict__ d_gcnt, Q36Tok8 gcnt, int G) {
    const int i = threadIdx.x;
    if (i < G) d_gcnt[i] = gcnt.v[i];
}

// ---- Cached non-dynamic environment flags (verified read-only across tests/ and engine/)
inline bool q36_env_peer_vs_c0() {
    static const bool v = std::getenv("STRATA_Q36_PEER_VS_C0") != nullptr;
    return v;
}
inline bool q36_env_peer_verify() {
    static const bool v = std::getenv("STRATA_Q36_PEER_VERIFY") != nullptr;
    return v;
}
inline bool q36_env_mtp_sampled() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_Q36_MTP_SAMPLED");
        return s != nullptr && std::strcmp(s, "0") != 0;
    }();
    return v;
}
inline bool q36_env_old_kernels() {
    static const bool v = std::getenv("STRATA_Q36_OLD_KERNELS") != nullptr;
    return v;
}
inline bool q36_env_verify() {
    static const bool v = std::getenv("STRATA_Q36_VERIFY") != nullptr;
    return v;
}

#include "q36_engine_kernels_attn.cuh"
#include "q36_engine_kernels_seq.cuh"
#include "q36_engine_model.cuh"

struct Engine {
#include "q36_engine_state.cuh"
#include "q36_engine_ops.cuh"
#include "q36_engine_forward.cuh"
#include "q36_engine_hybrid.cuh"
#include "q36_engine_batch.cuh"
};

#include "q36_engine_placement.cuh"
#include "q36_engine_serve.cuh"
}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, emb_file, dump_profile, expert_profile;
    int peer_device = -1, peer_slots = 0, peer_reserve = 600;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1;
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    int kv_mode = KV_FP32;   // --kv: fp32 (the default), fp16, fp8 (int8) or fp4 (q4_0, rotated)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--emb") emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "strata-q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--vision") vision = true;                                  // pictures (GENI): the encoder is strata-vision's
        else if (a == "--batch" || a == "--slots") batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--dump-expert-profile") dump_profile = next();   // STRP profile of the routing counts
        else if (a == "--peer-device") peer_device = std::atoi(next().c_str());        // the second card's tier
        else if (a == "--peer-slots") peer_slots = std::atoi(next().c_str());          // 0: as many as fit
        else if (a == "--peer-reserve-mib" || a == "--peer-reserve") peer_reserve = std::atoi(next().c_str());  // left free on the peer
        else if (a == "--expert-profile") expert_profile = next();                    // STRP v1 ranked pairs
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--kv" || a.rfind("--kv=", 0) == 0) {
            // the K / V cache's width: fp32 (default, the engine's own), fp16 (half), fp8/int8 (quarter) or fp4 (rotated q4_0).
            const std::string v = a == "--kv" ? next() : a.substr(5);
            if (v == "fp32" || v == "f32") kv_mode = KV_FP32;
            else if (v == "fp16" || v == "f16" || v == "half") kv_mode = KV_FP16;
            else if (v == "fp8" || v == "int8" || v == "q8" || v == "q8_0") kv_mode = KV_INT8;
            else if (v == "fp4" || v == "q4" || v == "q4_0") kv_mode = KV_Q4;
            else {
                std::fprintf(stderr, "strata-q36: --kv takes fp32, fp16, fp8 or fp4 (not %s)\n", v.c_str());
                return 2;
            }
        }
        else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-q36: --model is required\n"); return 2; }
    if (strata::core::apply_default_cuda_module_loading()) {
        std::fprintf(stderr, "strata-q36: volta-forever detected: setting CUDA_MODULE_LOADING=LAZY\n");
    }
#if !defined(_WIN32)
    setenv("STRATA_Q8_PACKED", "1", 0);   // the packed Q8_0 decode copy unless STRATA_Q8_PACKED is set otherwise
    setenv("STRATA_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("STRATA_MMQ_KQ") == nullptr) _putenv_s("STRATA_MMQ_KQ", "1");
    if (std::getenv("STRATA_Q8_PACKED") == nullptr) _putenv_s("STRATA_Q8_PACKED", "1");
#endif
    // Strata's fused prompt kernels for this family's formats (moe_fused_iq_q36.cu): the K-quant, Q6_K and Q8_0 gate/up
    // instances are opt-in for Flash-Next's packs; this engine sets them up by default (=0 keeps a format on MMQ), and in a build without MMQ the Turing set-up too
    // (own_only_switches.hpp, q36_entry_switches: the same switches on both entries, strata --model and the standalone strata-q36)
    for (const char* v : strata::prefill::q36_entry_switches(MMQ::built())) {
#if !defined(_WIN32)
        setenv(v, "1", 0);
#else
        if (std::getenv(v) == nullptr) _putenv_s(v, "1");
#endif
    }
    // A build without llama.cpp's MMQ (MMQ::built() false: strata_pf_own with mmq_absent.cpp) sets STRATA_PF_FUSED=1 unless explicitly overridden.
    {
        const int pf_now = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED"));
        if (pf_now < 0 && strata::prefill::fused_tile::q36_start_env(MMQ::built(), pf_now) == 1) {
#if !defined(_WIN32)
            setenv("STRATA_PF_FUSED", "1", 1);
#else
            _putenv_s("STRATA_PF_FUSED", "1");
#endif
        }
    }
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "strata-q36: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "strata-q36: bad --chunk / --max-context\n"); return 2; }
    Model m;
    std::string err;
    try {
        if (!load(model, m, err, mtp_d > 0)) { std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: %s\n", e.what());
        return 1;
    }
    Engine E;
    E.kv_mode = kv_mode;
    E.dump_profile = dump_profile;
    E.native_path = model;
    E.peer_device = peer_device;
    E.peer_slots = peer_slots;
    E.peer_reserve_mib = peer_reserve;
    E.expert_profile = expert_profile;
    E.use_graph = graph;
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
            const int ns = std::max(1, batch);
            size_t n_attn = m.has_mtp ? 1 : 0;
            for (const Layer& L : m.layers) if (L.attn) ++n_attn;
            const double kv_one = (double) kv_tok_bytes((size_t) m.g.n_head_kv, (size_t) m.g.head_dim, n_attn, kv_mode);
            const double kv_shared = (double) (m.g.n_head_kv * m.g.head_dim * 2 * 2);   // fp16 K / V copies for prompt attention
            const double sess_extra = std::max(0.0, (double) ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
            const int cap = ns > 1 ? 1024 : 4096;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                    chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "strata-q36: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, chunk);
    }
    E.init(m, ctx, chunk, batch, vision);
    if (!place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots, err)) {
        std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
        return 1;
    }
    E.expert_info = strata::qwen35::expert_info(m.layers, m.g.n_expert);   // #5012: what the placement left in VRAM
    struct Report {
        Engine& E;
        ~Report() {
            if (E.verify_k) std::fprintf(stderr, "strata-q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "strata-q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "strata-q36: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
            if (E.peer.entries > 0)   // --peer-device: what the second card computed, flag on only
                std::fprintf(stderr, "strata-q36: peer share: %lld batch entries on card %d in %lld layer launches "
                             "(%.1f per launch)\n", (long long) E.peer.entries, E.peer.device,
                             (long long) E.peer.launches,
                             E.peer.launches ? (double) E.peer.entries / (double) E.peer.launches : 0.0);
            if (E.peer.comp != nullptr && E.prompt_chunks > 0)   // S4: the prompt path's side of the tier
                std::fprintf(stderr, "strata-q36: prompt path: %lld chunk(s) ran on card 0 with the tier on CUDA%d, "
                             "which took no prompt row\n", E.prompt_chunks, E.peer.device);
            if (E.peer.comp != nullptr)   // S7: the run's tier summary (hits x blob bytes ~ the blobs read, hits x row
                E.tier_line(Engine::TierSnap{0, 0, 0, 0, 0, 0.0, 0.0}, " summary");   // bytes ~ the PCIe volume back)
            if (E.peer.comp != nullptr && E.peer.swaps > 0)   // S6: what the tier moved to follow the conversation
                std::fprintf(stderr, "strata-q36: peer tier motion: %lld swap(s), %.1f MiB of expert blobs copied to "
                             "card %d\n", E.peer.swaps, (double) E.peer.swap_bytes / (double) (1 << 20), E.peer.device);
        }
    } report{E};
    E.reset();
    E.mtp_d = m.has_mtp ? mtp_d : 0;
    if (draft_vocab < 0 && std::getenv("STRATA_Q36_DRAFT_VOCAB") != nullptr) draft_vocab = std::atoi(std::getenv("STRATA_Q36_DRAFT_VOCAB"));
    E.draft_n = std::max(0, draft_vocab);
    static const bool env_batch_mtp = [] {
        const char* s = std::getenv("STRATA_BATCH_MTP");
        return s != nullptr && std::strcmp(s, "0") != 0;
    }();
    E.bmtp = (batch_mtp || env_batch_mtp) && E.n_sess > 1 && E.mtp_d > 0;
    if (batch_mtp && !E.bmtp) std::fprintf(stderr, "strata-q36: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (warm) E.warmup();
    if (serve_mode) return serve(E);
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const Engine::TierSnap tstart = E.tier_snap();   // S7: the tier's counters for this rep alone
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
            if (E.peer.comp != nullptr) {   // S7: hits, PCIe volume and the wait on card 1, for this rep
                char where[32];
                std::snprintf(where, sizeof where, " rep %d", rep);
                E.tier_line(tstart, where);
            }
        }
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "strata-q36: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    gen.reserve((size_t) std::max(n_gen, 0));
    if (!emb_file.empty()) {
        if (!vision) { std::fprintf(stderr, "strata-q36: --emb needs --vision\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(emb_file, prompt, m.g.n_embd, {}, ir);
        if (!ve.empty()) { std::fprintf(stderr, "strata-q36: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "strata-q36: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        fix.reserve(16);
        drafts.reserve(16);
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks);
            offered += E.mtp_d;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
