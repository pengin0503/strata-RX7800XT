// mla_latent_attn.cu - Absorbed-MLA attention over a latent KV cache (see strata/kernels/mla_latent_attn.hpp).
// Clean-room online-softmax + split-K merge: S = scale * (q_abs . c + q_rope . k_pe), O += P c.
// Kernels: mla_fast_kernel<RM,SR,CT> (R=512, P=64 fp32 SIMT), mla_generic_kernel<NC> (any R<=1024), mla_merge_kernel.
#include "strata/kernels/mla_latent_attn.hpp"

#include <cuda_fp16.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kBN = 16;           // slots per key tile
constexpr int kUnit = 64;         // slots per round-robin unit of the split-K assignment
constexpr int kPreCap = 1024;     // rows of one block resolved up front (shared-memory table)
constexpr int kR = 512, kP = 64, kW = kR + kP;
constexpr int kMaxSplit = 256;
constexpr int kDefaultSplitCap = 64;
constexpr int kLongCtx = 65536;
__device__ __forceinline__ float neg_inf() { return __int_as_float(static_cast<int>(0xff800000u)); }

struct DevArgs {
    const float* q_abs; const float* q_rope;
    int64_t qa_tok, qa_head, qr_tok, qr_head;
    const void* lat; const void* scales; const void* pe;   // pe == nullptr: k_pe interleaved after c_lat in the lat row
    const void* lat_old; int recent;                       // study switch: slots below n_kv - recent come from lat_old (fp32 caches)
    int64_t lat_stride, scale_stride, pe_stride;
    const int* page_table; int page_size; int64_t pt_tok;
    int kv_base, n_kv; const int* kv_base_dev; const int* n_kv_dev; int n_kv_dev_stride;
    const int* kv_pos; const int* q_pos; int window; int nkv_cap; const uint32_t* sel_mask; int mask_words;
    const int* sel; int n_sel; int64_t sel_tok;
    float* out; int64_t out_tok, out_head; const float* sinks;
    float* part; float* pmd;
    int H, T, R, P, nsplit, max_idx, direct, zero_empty, type;
    float scale;
};

#include "mla_latent_attn_kernels.cuh"

// ---- host side
struct DevInfo { std::atomic<int> state{0}; int sm = 0, cc = 0, smem_optin = 0; };
const DevInfo& dev_info() {
    static DevInfo infos[32];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        dev = 0;
    }
    DevInfo& d = infos[dev];
    if (d.state.load(std::memory_order_acquire) != 2) {
        int expected = 0;
        if (d.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            int sm = 0, maj = 0, mnr = 0, so = 0;
            if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) (void) cudaGetLastError();
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) (void) cudaGetLastError();
            if (cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) (void) cudaGetLastError();
            if (cudaDeviceGetAttribute(&so, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || so <= 0) {
                (void) cudaGetLastError();
                if (cudaDeviceGetAttribute(&so, cudaDevAttrMaxSharedMemoryPerBlock, dev) != cudaSuccess) (void) cudaGetLastError();
            }
            d.sm = sm > 0 ? sm : 1; d.cc = maj * 10 + mnr; d.smem_optin = so > 0 ? so : 49152;
            d.state.store(2, std::memory_order_release);
        } else {
            while (d.state.load(std::memory_order_acquire) != 2) {}
        }
    }
    return d;
}

#if defined(STRATA_USE_HIP)
constexpr bool kTcCompiled = false;   // the mma.sync kernels are PTX: not built for AMD, the scalar fp32 kernels serve every precision
#else
constexpr bool kTcCompiled = true;
#endif
enum Variant { kVarFast16 = 1, kVarFast8 = 2, kVarGeneric = 3, kVarTcFast = 4, kVarTcSplit = 5, kVarWmma = 6 };

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

bool fast_ok(const MlaLatentArgs& a, int64_t lat_stride, int64_t pe_stride) {
    if (a.R != kR || a.P != kP) return false;
    if (!aligned16(a.q_abs) || !aligned16(a.q_rope) || !aligned16(a.out) || (a.qa_tok | a.qa_head | a.qr_tok | a.qr_head | a.out_tok | a.out_head) & 3) return false;
    if (a.part && (!aligned16(a.part))) return false;
    const size_t es = a.type == MlaCacheType::kF32 ? 4 : a.type == MlaCacheType::kF16 ? 2 : 1;
    if (!aligned16(a.lat) || (static_cast<size_t>(lat_stride) * es) & 15) return false;
    if (a.pe && (!aligned16(a.pe) || (static_cast<size_t>(pe_stride) * (a.type == MlaCacheType::kF32 ? 4 : 2)) & 15)) return false;
    if (a.type == MlaCacheType::kQ8_0 && (!a.pe || !a.lat_scales)) return false;
    // the fused row of an interleaved cache has P values right after R: 16 B alignment of that row start is covered by lat_stride % 16 B
    return true;
}

struct Resolved { int64_t lat_stride, scale_stride, pe_stride; };

Resolved resolve_strides(const MlaLatentArgs& a) {
    Resolved r;
    r.lat_stride = a.lat_stride ? a.lat_stride : (a.pe ? a.R : a.R + a.P);
    r.scale_stride = a.scale_stride ? a.scale_stride : a.R / 32;
    r.pe_stride = a.pe_stride ? a.pe_stride : a.P;
    return r;
}

cudaError_t validate(const MlaLatentArgs& a) {
    if (a.n_head <= 0 || a.n_tok <= 0 || a.R <= 0 || a.P < 0 || a.R % 4 || a.R > 1024) return cudaErrorInvalidValue;
    if (!a.q_abs || !a.q_rope || !a.lat) return cudaErrorInvalidValue;
    if (a.type == MlaCacheType::kQ8_0 && (!a.pe || !a.lat_scales || a.R % 32)) return cudaErrorInvalidValue;
    if (a.type == MlaCacheType::kF16x2) {   // the WMMA kernel: AMD only, R = 512, P = 64, interleaved k_pe, dense visibility, 16 B aligned rows
#if !defined(STRATA_USE_HIP)
        return cudaErrorInvalidValue;
#endif
        if (a.R != 512 || a.P != 64 || a.pe || a.kv_pos || a.sel || a.sel_mask || a.page_table || a.lat_stride != 1152 || (reinterpret_cast<uintptr_t>(a.lat) & 15u)) return cudaErrorInvalidValue;
    }
    if (a.page_table && a.page_size <= 0) return cudaErrorInvalidValue;
    if ((a.kv_pos || a.n_kv_cap_by_qpos) && !a.q_pos) return cudaErrorInvalidValue;
    if (a.sel_mask && a.mask_words <= 0) return cudaErrorInvalidValue;
    if (a.sel ? a.n_sel <= 0 : a.max_kv <= 0) return cudaErrorInvalidValue;
    if (a.n_tok > 65535 || static_cast<int64_t>(a.n_head) * a.n_tok > 0x7fffffffLL) return cudaErrorInvalidValue;
    return cudaSuccess;
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

struct Chosen { int variant, rm, n_split, split_len; };

bool mma_allowed(const MlaLatentArgs& a) {
    static const bool env_off = []() {
        const char* e = std::getenv("STRATA_MLA_MMA");
        return e != nullptr && e[0] == '0';
    }();
    return a.allow_mma && !env_off;
}

// kAuto: fp32 stays scalar; fp16/Q8_0 use split TC on sm_80+.
bool tc_by_default(const MlaLatentArgs& a, const DevInfo& d) { return d.cc >= 80 && a.type != MlaCacheType::kF32; }

// Single-plane TC split-K cost model.
int pick_splits_tc(long tiles, long resident, int units, int cap) {
    const int hi = units < cap ? units : cap;
    int best = 1;
    double best_cost = 1e30;
    for (int n = 1; n <= hi; ++n) {
        const long waves = (tiles * n + resident - 1) / resident;
        const double per_block = 0.8 + static_cast<double>((units + n - 1) / n);
        const double cost = static_cast<double>(waves) * per_block + 0.05 * n;
        if (cost < best_cost) { best_cost = cost; best = n; }
    }
    return best;
}

Chosen choose(const MlaLatentArgs& a) {
    const DevInfo& d = dev_info();
    const Resolved rs = resolve_strides(a);
    Chosen c{kVarGeneric, 1, 1, 16};
    if (a.type == MlaCacheType::kF16x2) { c.variant = kVarWmma; c.rm = 16; }
    else if (fast_ok(a, rs.lat_stride, rs.pe_stride) && d.cc >= 61) {
        if (d.smem_optin >= static_cast<int>(fast_smem_bytes(16))) { c.variant = kVarFast16; c.rm = 16; }
        else if (d.smem_optin >= static_cast<int>(fast_smem_bytes(8))) { c.variant = kVarFast8; c.rm = 8; }
        // STRATA_MLA_FORCE=rm8|generic: test hooks that run the small-shared-memory (sm_75) variant or the generic kernel on any device
        static const int force = []() {
            const char* force_env = std::getenv("STRATA_MLA_FORCE");
            return !force_env ? 0 : !std::strcmp(force_env, "rm8") ? 1 : !std::strcmp(force_env, "generic") ? 2 : 0;
        }();
        if (force == 1 && d.smem_optin >= static_cast<int>(fast_smem_bytes(8))) { c.variant = kVarFast8; c.rm = 8; }
        if (force == 2) { c.variant = kVarGeneric; c.rm = 1; }
        const bool want_tc = a.precision == MlaPrecision::kTcFast || a.precision == MlaPrecision::kTcSplit || (a.precision == MlaPrecision::kAuto && tc_by_default(a, d));
        if (force == 0 && want_tc && mma_allowed(a) && kTcCompiled && d.cc >= 75 && d.smem_optin >= static_cast<int>(tc_smem_bytes(false, 2, false))) {
            c.variant = (a.precision == MlaPrecision::kTcFast) ? kVarTcFast : kVarTcSplit;
            static const int split_mt2 = []() {
                const char* mt_env = std::getenv("STRATA_MLA_SPLIT_MT");
                if (mt_env != nullptr && mt_env[0] != '\0') {
                    char* end = nullptr;
                    const long parsed = std::strtol(mt_env, &end, 10);
                    if (end != mt_env) return static_cast<int>(parsed);
                }
                return 2;
            }();
            c.rm = (c.variant == kVarTcSplit && split_mt2 == 2 && d.smem_optin >= static_cast<int>(tc_smem_bytes(false, 2, true)) && a.n_head % 32 == 0 && a.n_tok >= 16 && !a.bit_exact_per_query) ? 32 : (c.variant == kVarTcFast && a.n_head % 32 == 0 && (static_cast<long>(a.n_tok) * (a.n_head / 32) >= 16 || (a.type == MlaCacheType::kQ8_0 && a.n_head >= 128 && d.sm >= 96)) && !a.bit_exact_per_query) ? 32 : 16;
        }
    }
    const int max_idx = a.sel ? a.n_sel : a.max_kv;
    const int heads_per_blk = c.variant == kVarGeneric ? 1 : c.rm;
    const long tiles = static_cast<long>(a.bit_exact_per_query ? 1 : a.n_tok) * ceil_div(a.n_head, heads_per_blk);
    const int units = ceil_div(max_idx, kUnit);
    const int cap = max_idx >= kLongCtx ? kMaxSplit : kDefaultSplitCap;
    int ns;
    if (a.n_split > 0) ns = a.n_split < kMaxSplit ? a.n_split : kMaxSplit;
    else if (c.variant == kVarTcFast) {
        ns = pick_splits_tc(tiles, static_cast<long>(d.sm) * (c.rm == 32 ? 1 : 2), units, cap);
    } else {
        const long target = 2L * d.sm;   // two waves at one block per SM (the scalar and the split kernels; Ling's choice, unchanged)
        ns = static_cast<int>((target + tiles - 1) / tiles);
        if (ns > cap) ns = cap;
        if (ns > units) ns = units;
    }
    if (ns < 1) ns = 1;
    c.n_split = ns;
    c.split_len = kUnit;
    return c;
}

template <typename Kern, typename... Args>
cudaError_t launch_k(Kern k, dim3 g, dim3 b, size_t smem, cudaStream_t st, bool pdl, Args... args) {
#if defined(STRATA_USE_HIP)
    (void)pdl;   // no programmatic dependent launch on AMD
    hipLaunchKernelGGL(k, g, b, smem, st, args...);
    return hipGetLastError();
#else
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    if (pdl && dev_info().cc >= 90) { cfg.attrs = at; cfg.numAttrs = 1; }
    return cudaLaunchKernelEx(&cfg, k, args...);
#endif
}

// Set max dynamic smem once per (kernel, device) with a lock-free fast path.
template <typename K>
cudaError_t set_smem(K kernel, size_t bytes) {
    if (bytes > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        bytes > static_cast<size_t>(dev_info().smem_optin))
        return cudaErrorInvalidValue;
    if (bytes <= 48 * 1024) return cudaSuccess;
    struct Entry { const void* key; int dev; };
    static Entry done[128];
    static std::atomic<int> n_done{0};
    static std::mutex mu;
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return dev_err != cudaSuccess ? dev_err : cudaErrorInvalidDevice;
    }
    const void* key = reinterpret_cast<const void*>(kernel);
    int n = n_done.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) if (done[i].key == key && done[i].dev == dev) return cudaSuccess;
    std::lock_guard<std::mutex> lk(mu);
    n = n_done.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) if (done[i].key == key && done[i].dev == dev) return cudaSuccess;
    const cudaError_t attr_err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    if (attr_err != cudaSuccess) {
        (void) cudaGetLastError();
        return attr_err;
    }
    if (n < 128) { done[n] = {key, dev}; n_done.store(n + 1, std::memory_order_release); }
    return cudaSuccess;
}

template <int RM, int SR>
cudaError_t launch_fast(const DevArgs& d, MlaCacheType type, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = fast_smem_bytes(RM);
    cudaError_t e = cudaSuccess;
    switch (type) {
        case MlaCacheType::kF32: e = set_smem(mla_fast_kernel<RM, SR, 0>, sm); return e != cudaSuccess ? e : launch_k(mla_fast_kernel<RM, SR, 0>, grid, dim3(kThreads), sm, st, pdl, d);
        case MlaCacheType::kF16: e = set_smem(mla_fast_kernel<RM, SR, 1>, sm); return e != cudaSuccess ? e : launch_k(mla_fast_kernel<RM, SR, 1>, grid, dim3(kThreads), sm, st, pdl, d);
        default: e = set_smem(mla_fast_kernel<RM, SR, 2>, sm); return e != cudaSuccess ? e : launch_k(mla_fast_kernel<RM, SR, 2>, grid, dim3(kThreads), sm, st, pdl, d);
    }
}

template <int CT, bool SPLIT, int MT>
cudaError_t launch_tc_t(const DevArgs& d, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = tc_smem_bytes(CT == 1 || (CT == 2 && !SPLIT), MT, SPLIT);
    const cudaError_t e = set_smem(mla_tc_kernel<CT, SPLIT, MT>, sm);
    if (e != cudaSuccess) return e;
    return launch_k(mla_tc_kernel<CT, SPLIT, MT>, grid, dim3(kThreads), sm, st, pdl, d);
}

// mt32: 32 heads a block (single-plane mode only)
cudaError_t launch_tc(const DevArgs& d, MlaCacheType type, bool split, bool mt32, dim3 grid, cudaStream_t st, bool pdl) {
    switch (type) {
        case MlaCacheType::kF32: return split ? (mt32 ? launch_tc_t<0, true, 2>(d, grid, st, pdl) : launch_tc_t<0, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<0, false, 2>(d, grid, st, pdl) : launch_tc_t<0, false, 1>(d, grid, st, pdl);
        case MlaCacheType::kF16: return split ? (mt32 ? launch_tc_t<1, true, 2>(d, grid, st, pdl) : launch_tc_t<1, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<1, false, 2>(d, grid, st, pdl) : launch_tc_t<1, false, 1>(d, grid, st, pdl);
        default: return split ? (mt32 ? launch_tc_t<2, true, 2>(d, grid, st, pdl) : launch_tc_t<2, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<2, false, 2>(d, grid, st, pdl) : launch_tc_t<2, false, 1>(d, grid, st, pdl);
    }
}

template <int NC>
cudaError_t launch_generic(const DevArgs& d, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = (static_cast<size_t>(d.R) * 9 + static_cast<size_t>(d.P) + 16) * 4;
    const cudaError_t e = set_smem(mla_generic_kernel<NC>, sm);
    if (e != cudaSuccess) return e;
    return launch_k(mla_generic_kernel<NC>, grid, dim3(kThreads), sm, st, pdl, d);
}

void fill_dev(const MlaLatentArgs& a, const Chosen& c, bool direct, bool zero_empty, float* part, float* pmd, DevArgs* d) {
    const Resolved rs = resolve_strides(a);
    d->q_abs = a.q_abs; d->q_rope = a.q_rope;
    d->qa_tok = a.qa_tok; d->qa_head = a.qa_head; d->qr_tok = a.qr_tok; d->qr_head = a.qr_head;
    d->lat = a.lat; d->scales = a.lat_scales; d->pe = a.pe; d->lat_old = a.lat_old; d->recent = a.recent;
    d->lat_stride = rs.lat_stride; d->scale_stride = rs.scale_stride; d->pe_stride = rs.pe_stride;
    d->page_table = a.page_table; d->page_size = a.page_size; d->pt_tok = a.pt_tok;
    d->kv_base = a.kv_base; d->kv_base_dev = a.kv_base_dev; d->n_kv = a.n_kv; d->n_kv_dev = a.n_kv_dev; d->n_kv_dev_stride = a.n_kv_dev_stride;
    d->kv_pos = a.kv_pos; d->q_pos = a.q_pos; d->window = a.window; d->nkv_cap = a.n_kv_cap_by_qpos ? 1 : 0; d->sel_mask = a.sel_mask; d->mask_words = a.mask_words;
    d->sel = a.sel; d->n_sel = a.n_sel; d->sel_tok = a.sel_tok;
    d->out = a.out; d->out_tok = a.out_tok; d->out_head = a.out_head; d->sinks = a.sinks;
    d->part = part; d->pmd = pmd;
    d->H = a.n_head; d->T = a.n_tok; d->R = a.R; d->P = a.P;
    d->nsplit = c.n_split; d->max_idx = a.sel ? a.n_sel : a.max_kv; d->zero_empty = zero_empty ? 1 : 0; d->direct = direct ? 1 : 0; d->type = static_cast<int>(a.type);
    d->scale = a.scale;
}

cudaError_t launch_main(const MlaLatentArgs& a, const Chosen& c, bool direct, bool zero_empty, float* part, float* pmd, cudaStream_t st) {
    DevArgs d;
    fill_dev(a, c, direct, zero_empty, part, pmd, &d);
    if (c.variant == kVarTcFast || c.variant == kVarTcSplit) return launch_tc(d, a.type, c.variant == kVarTcSplit, c.rm == 32, dim3(a.n_tok, ceil_div(a.n_head, c.rm), c.n_split), st, a.use_pdl);
    if (c.variant == kVarWmma) {
        const cudaError_t e = set_smem(mla_wmma_kernel, mw_smem_bytes());
        if (e != cudaSuccess) return e;
        return launch_k(mla_wmma_kernel, dim3(a.n_tok, ceil_div(a.n_head, 16), c.n_split), dim3(kThreads), mw_smem_bytes(), st, a.use_pdl, d);
    }
    if (c.variant == kVarFast16) return launch_fast<16, 8>(d, a.type, dim3(a.n_tok, ceil_div(a.n_head, 16), c.n_split), st, a.use_pdl);
    if (c.variant == kVarFast8) return launch_fast<8, 4>(d, a.type, dim3(a.n_tok, ceil_div(a.n_head, 8), c.n_split), st, a.use_pdl);
    const dim3 grid(a.n_head, c.n_split, a.n_tok);
    if (a.R <= 128) return launch_generic<4>(d, grid, st, a.use_pdl);
    if (a.R <= 256) return launch_generic<8>(d, grid, st, a.use_pdl);
    if (a.R <= 512) return launch_generic<16>(d, grid, st, a.use_pdl);
    return launch_generic<32>(d, grid, st, a.use_pdl);
}

size_t part_floats_of(const MlaLatentArgs& a, int ns) { return static_cast<size_t>(a.n_head) * a.n_tok * ns * a.R; }
size_t pmd_floats_of(const MlaLatentArgs& a, int ns) { return static_cast<size_t>(a.n_head) * a.n_tok * ns * 2; }

cudaError_t get_buffers(const MlaLatentArgs& a, int ns, float** part, float** pmd) {
    *part = a.part; *pmd = a.pmd;
    if (*part && *pmd) return (aligned16(*part) && aligned16(*pmd)) ? cudaSuccess : cudaErrorInvalidValue;
    const size_t pf = (part_floats_of(a, ns) + 63) & ~size_t(63), mf = pmd_floats_of(a, ns);
    if (!a.workspace || !aligned16(a.workspace) || a.workspace_bytes < (pf + mf) * 4) return cudaErrorInvalidValue;
    float* base = static_cast<float*>(a.workspace);
    if (!*part) *part = base;
    if (!*pmd) *pmd = base + pf;
    return (aligned16(*part) && aligned16(*pmd)) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t launch_merge(const MlaLatentArgs& a, const Chosen& c, float* part, float* pmd, cudaStream_t st) {
    DevArgs d;
    fill_dev(a, c, false, false, part, pmd, &d);
    return launch_k(mla_merge_kernel, dim3(static_cast<unsigned>(static_cast<int64_t>(a.n_head) * a.n_tok)), dim3(128), 0, st, a.use_pdl, d);
}

// Sets the dynamic shared-memory attributes of the kernels a call will use, so that a launch inside a captured graph configures nothing.
template <int CT, bool SPLIT, int MT>
void prep_tc() { set_smem(mla_tc_kernel<CT, SPLIT, MT>, tc_smem_bytes(CT == 1 || (CT == 2 && !SPLIT), MT, SPLIT)); }

void prepare_kernels(const Chosen& c, const MlaLatentArgs& a) {
    const int ct = static_cast<int>(a.type);
    if (c.variant == kVarTcSplit) {
        if (c.rm == 32) { if (ct == 0) prep_tc<0, true, 2>(); else if (ct == 1) prep_tc<1, true, 2>(); else prep_tc<2, true, 2>(); }
        else { if (ct == 0) prep_tc<0, true, 1>(); else if (ct == 1) prep_tc<1, true, 1>(); else prep_tc<2, true, 1>(); }
    }
    if (c.variant == kVarTcFast) {
        if (c.rm == 32) { if (ct == 0) prep_tc<0, false, 2>(); else if (ct == 1) prep_tc<1, false, 2>(); else prep_tc<2, false, 2>(); }
        else { if (ct == 0) prep_tc<0, false, 1>(); else if (ct == 1) prep_tc<1, false, 1>(); else prep_tc<2, false, 1>(); }
    }
    if (c.variant == kVarWmma) {
        set_smem(mla_wmma_kernel, mw_smem_bytes());
    } else if (c.variant == kVarFast16) {
        if (ct == 0) set_smem(mla_fast_kernel<16, 8, 0>, fast_smem_bytes(16)); else if (ct == 1) set_smem(mla_fast_kernel<16, 8, 1>, fast_smem_bytes(16)); else set_smem(mla_fast_kernel<16, 8, 2>, fast_smem_bytes(16));
    } else if (c.variant == kVarFast8) {
        if (ct == 0) set_smem(mla_fast_kernel<8, 4, 0>, fast_smem_bytes(8)); else if (ct == 1) set_smem(mla_fast_kernel<8, 4, 1>, fast_smem_bytes(8)); else set_smem(mla_fast_kernel<8, 4, 2>, fast_smem_bytes(8));
    }
}

}  // namespace

int mla_latent_suggest_splits(int n_head, int n_tok, int max_kv, MlaCacheType type, MlaPrecision precision, bool bit_exact_per_query) {
    // the plan depends on the geometry only: aligned dummy pointers stand in for the buffers
    const float* f = reinterpret_cast<const float*>(static_cast<uintptr_t>(4096));
    MlaLatentArgs a;
    a.n_head = n_head; a.n_tok = n_tok; a.scale = 1.0f;
    a.q_abs = f; a.qa_tok = static_cast<int64_t>(n_head) * 512; a.qa_head = 512;
    a.q_rope = f; a.qr_tok = static_cast<int64_t>(n_head) * 64; a.qr_head = 64;
    a.lat = f; a.type = type; a.pe = (type == MlaCacheType::kF32 || type == MlaCacheType::kF16x2) ? nullptr : f; a.lat_scales = f;
    if (type == MlaCacheType::kF16x2) a.lat_stride = 1152;
    a.max_kv = max_kv; a.precision = precision; a.bit_exact_per_query = bit_exact_per_query;
    MlaLatentPlan p;
    return mla_latent_plan(a, &p) == cudaSuccess ? p.n_split : 1;
}

cudaError_t mla_latent_plan(const MlaLatentArgs& a, MlaLatentPlan* plan) {
    if (validate(a) != cudaSuccess) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    prepare_kernels(c, a);
    if (plan) {
        plan->n_split = c.n_split; plan->split_len = c.split_len; plan->variant = c.variant; plan->tensor_core = c.variant >= kVarTcFast;
        plan->part_floats = part_floats_of(a, c.n_split); plan->pmd_floats = pmd_floats_of(a, c.n_split);
        plan->workspace_bytes = c.n_split == 1 ? 0 : (((plan->part_floats + 63) & ~size_t(63)) + plan->pmd_floats) * 4;
        plan->name = c.variant == kVarWmma ? "wmma-f16x2" : c.variant == kVarFast16 ? "simt-fp32-rm16" : c.variant == kVarFast8 ? "simt-fp32-rm8" : c.variant == kVarTcSplit ? "tc-split" : c.variant == kVarTcFast ? "tc-fast" : "generic";
    }
    return cudaSuccess;
}

cudaError_t mla_latent_attn_partials(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    return launch_main(a, c, false, true, part, pmd, st);
}

cudaError_t mla_latent_attn_merge(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess || !a.out) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    return launch_merge(a, c, part, pmd, st);
}

cudaError_t mla_latent_attn(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess || !a.out) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    if (c.n_split == 1) return launch_main(a, c, true, false, nullptr, nullptr, st);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    e = launch_main(a, c, false, false, part, pmd, st);
    if (e != cudaSuccess) return e;
    return launch_merge(a, c, part, pmd, st);
}

}  // namespace strata::kernels

