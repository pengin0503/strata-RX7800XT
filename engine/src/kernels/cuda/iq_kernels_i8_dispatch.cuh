// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: native_expert_i8 host dispatch).
void native_expert_set_mode(int mode, int phase) {
#if STRATA_EXP_LAYOUTS
    g_exp_mode = mode;
#else
    (void) mode;
#endif
    g_exp_phase = phase;
}

namespace {
bool g_grouped_v1 = env_on("STRATA_GROUPED_V1");
#include "i8_expert.cuh"   // OWN-I8: our own int8 dot-product kernels (native_expert_i8 below)
// OWN-I8: STRATA_EXPERT_I8, read once: 1 = on, 0 = off, -1 = not set (then the card class decides: i8_expert_rule.hpp)
std::atomic<bool> g_i8_mmq_free{false};   // set before main by a build without MMQ (native_expert_i8_set_mmq_free)
int i8_switch_raw() {
    return strata::kernels::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
}
// PR #8473 opt-in (default OFF): allow signed i-quant & IQ4_XS down types (16/17/18/21/22/23) on native_expert_i8.
bool i8_iq_down_enabled() noexcept {
    return env_on("STRATA_I8_IQ_DOWN");
}
int i8_switch_state() { return strata::kernels::i8_switch_effective(i8_switch_raw(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
// the current device's gcnArchName, read once per device (a HIP card; "" on a CUDA card)
const char* i8_device_gcn() {
#if defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return "";
    const IqDevProps* dp = iq_dev_props(dev);
    return dp ? dp->gcn_arch : "";
#else
    return "";
#endif
}
// TUNE-0216: the Volta rule of the int8 kernels (i8_expert_rule.hpp, i8_tile_two_blocks; the global grid of I8Smem GG) - on for a compute capability 7.0 card unless
// STRATA_I8_SM70=0; the multiprocessor's shared memory and the per-block reservation read once per device.  A HIP card: off.
struct I8Volta {
    bool on = false;
    size_t smem_sm = 0, reserved = 0;
};
I8Volta i8_volta() {
#if defined(__HIPCC__)
    return {};
#else
    const int sw = strata::kernels::i8_switch_parse(std::getenv("STRATA_I8_SM70"));
    int dev = 0;
    if (!strata::kernels::i8_volta_rule_on(sw) || cudaGetDevice(&dev) != cudaSuccess) return {};
    const IqDevProps* dp = iq_dev_props(dev);
    if (dp == nullptr) return {};
    return {strata::cc_of(dp->major, dp->minor) == 70 && dp->smem_sm > 0, dp->smem_sm, dp->smem_reserved};
#endif
}
}  // namespace

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }

size_t native_expert_i8_smem_limit() noexcept { return i8_smem_limit(); }

NativeExpertI8Launch native_expert_i8_last_launch() noexcept {
    std::lock_guard<std::mutex> lk(g_i8_last_mu);
    return {g_i8_last.tile, g_i8_last.gu_bytes, g_i8_last.down_bytes, g_i8_last.gu_err, g_i8_last.down_err};
}

int native_expert_i8_probe_launch(size_t bytes) noexcept {
#if !defined(__HIPCC__)
    return i8_smem_launches(bytes) ? 1 : 0;
#else
    (void) bytes;
    return -1;
#endif
}

bool native_expert_i8_prompt(const NativeExpertLayout& L, int64_t group_entries) noexcept {
    const int st = i8_switch_state();
    if (st == 0 || group_entries < kI8MinGroupEntries) return false;   // before any device query
    return i8_expert_takes(st, i8_device_gcn(), group_entries, native_expert_i8_supported(L));
}

bool native_expert_i8_by_default() noexcept { return i8_expert_class_default(i8_switch_raw(), i8_device_gcn(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
void native_expert_i8_set_mmq_free() noexcept { g_i8_mmq_free.store(true, std::memory_order_relaxed); }
// The P100 class rule (i8_expert_rule.hpp, i8_chunk_default_allows; declared in prefill.cpp, the one caller): is the int8 DEFAULT of this process the one that gives way to the FP16
// path from the stream floor up?  True only on a Tesla P100 (compute capability 6.0) in a build without MMQ with STRATA_EXPERT_I8 not set; a set value, a build with MMQ, any other
// card and a HIP card: false (no size limit).
bool native_expert_i8_floor_gated() noexcept {
    if (i8_switch_raw() != -1 || !g_i8_mmq_free.load(std::memory_order_relaxed)) return false;   // before any device query
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const IqDevProps* dp = iq_dev_props(dev);
    return dp != nullptr && dp->major == 6 && dp->minor == 0;
#else
    return false;
#endif
}

// OWN-I8 few-rows route: STRATA_I8_FEWROWS read once (not set = the card's class default, 0 = off, N = a limit of N rows per expert); the class default asks the
// current device's compute capability (a HIP card has none that matters: the CUDA rule's 10)
int native_expert_i8_few_rows_limit() noexcept {
    const char* const text = std::getenv("STRATA_I8_FEWROWS");
    if (i8_switch_state() == 0) return 0;
    int major = 0, minor = 0;
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        if (const IqDevProps* dp = iq_dev_props(dev)) {
            major = dp->major;
            minor = dp->minor;
        }
    }
#endif
    return i8_fewrows_limit(text, i8_fewrows_class_default(major, minor));
}

size_t native_expert_i8_scratch_bytes(int64_t cap_entries, int64_t cap_groups, int64_t n_ff) {
    if (cap_entries < 0 || cap_groups < 0 || n_ff < 0) return 0;
    const size_t hqb = ((size_t) cap_entries * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;   // as native_expert_i8 carves it
    return hqb + (size_t) (cap_groups + 1) * sizeof(int32_t);
}

bool native_expert_i8_supported(const NativeExpertLayout& L) noexcept {
    return i8_gu_type(L.gu_type) && i8_d_type(L.d_type) && (!i8_d_iquant_type(L.d_type) || i8_iq_down_enabled()) &&
           !L.gu_nib && L.tail_off == 0 && L.had_block == 0 && L.n_embd > 0 && L.n_ff > 0 && L.n_embd % 256 == 0 &&
           L.n_ff % 128 == 0 && (i8_block_vals(L.d_type) != 256 || L.n_ff % 256 == 0) && L.n_embd % 64 == 0 && L.bytes < ((size_t) 1 << 32) &&   // 32-bit byte offsets inside one expert's blob
           i8_smem_bytes(L.gu_type, L.d_type, 2) <= i8_smem_limit();                  // the smallest tile fits the device's shared memory per block
}

void native_expert_i8_quantize(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_rows <= 0 || n_cols <= 0 || !x || !y) return;
    const long long n = (long long) n_rows * n_cols;
    if (n_cols % 32 != 0) { std::fprintf(stderr, "native_expert_i8_quantize: %lld columns\n", (long long) n_cols); std::exit(1); }
    i8_quantize_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("native_expert_i8_quantize");
}

namespace {
struct I8RecArg {
    uint32_t w[kI8PutRecordMax / 4];
};
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(128, 4) i8_put_record_kernel(const I8RecArg a, uint32_t* __restrict__ dst, int nw) {
    if ((nw & 3) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const int nw4 = nw >> 2;
        for (int i = threadIdx.x; i < nw4; i += blockDim.x) {
            const int b = i << 2;
            d4[i] = make_uint4(a.w[b + 0], a.w[b + 1], a.w[b + 2], a.w[b + 3]);
        }
        return;
    }
    for (int i = threadIdx.x; i < nw; i += blockDim.x) dst[i] = a.w[i];
}
#else
__global__ void __launch_bounds__(128) i8_put_record_kernel(const I8RecArg a, uint32_t* __restrict__ dst, int nw) {
    for (int i = threadIdx.x; i < nw; i += blockDim.x) dst[i] = a.w[i];
}
#endif
}  // namespace

bool native_expert_i8_put_record(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return true;
    if (bytes > kI8PutRecordMax || bytes % 4 != 0 || dst == nullptr || src == nullptr) return false;
    I8RecArg a{};
    std::memcpy(a.w, src, bytes);
    i8_put_record_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(a, (uint32_t*) dst, (int) (bytes / 4));
    return cudaGetLastError() == cudaSuccess;
}

void native_expert_i8(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                      void* scratch, float* out, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!native_expert_i8_supported(L)) {
        std::fprintf(stderr, "native_expert_i8: gate/up type %d, down type %d at %lld x %lld is not covered\n", L.gu_type, L.d_type,
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if ((size_t) cap_entries * (size_t) (std::max(L.n_embd, L.n_ff) / 32 * 36) >= ((size_t) 1 << 32)) {   // 32-bit byte offsets of the activation rows
        std::fprintf(stderr, "native_expert_i8: %lld entries at %lld x %lld exceed 4 GiB of activation rows\n", (long long) cap_entries,
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    // scratch: the H blocks (q8_1, one per 32 features and entry), then the tile table (cap_groups + 1 ints)
    block_q8_1* hq = (block_q8_1*) scratch;
    const size_t hqb = ((size_t) cap_entries * (size_t) (L.n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;
    int32_t* tile_off = (int32_t*) ((uint8_t*) scratch + hqb);
    int tm = i8_env_int("STRATA_I8_TM", 0);   // research: the tile code (2, 3 or 4 rows of 16 entries per thread -> 32, 48 or 64 entries; 8 = variant B, 128 entries)
    const int64_t avg = cap_entries / cap_groups;
    const bool b_ok = L.n_embd % 128 == 0 && L.n_ff % 64 == 0;
    const bool tm_set = tm > 0;
    if (tm <= 0) tm = (avg >= 96 && b_ok) ? 8 : (int) std::max<int64_t>(2, std::min<int64_t>(4, (avg + 8) / 16));
    const I8Volta vo = i8_volta();
    // tile 5: the Volta tensor-core form (i8h_volta.cuh; bit-identical output), on a compute capability 7.0 card for the formats it covers
#if defined(__HIPCC__)
    const bool h_ok = false;   // (i8h_volta.cuh is CUDA only: i8_volta() is off on HIP)
#else
    const bool h_ok = vo.on && i8h_type(L.gu_type) && i8h_type(L.d_type) && L.n_ff % 32 == 0 && L.n_embd % 64 == 0;
#endif
    if (tm == 5 && !h_ok) tm = 4;
    if (tm != 5) tm = tm <= 2 ? 2 : tm == 3 ? 3 : tm >= 8 && b_ok && i8_tile8_type(L.gu_type) && i8_tile8_type(L.d_type) ? 8 : 4;   // (the K-quants and Q5_1 have no tile 8)
    // Volta (i8_expert_rule.hpp, i8_tile_two_blocks): the big-grid formats read their grid from global memory, and the pick is lowered to the largest tile that keeps two blocks
    // per multiprocessor (a tile set by STRATA_I8_TM is kept; STRATA_I8_SM70=0 turns both off)
    const bool gg = vo.on && (i8_gg_type(L.gu_type) || i8_gg_type(L.d_type));
    if (vo.on && !tm_set) tm = strata::kernels::i8_tile_two_blocks(tm, i8_smem_bytes(L.gu_type, L.d_type, 2, gg), i8_smem_bytes(L.gu_type, L.d_type, 3, gg),
                                                                  i8_smem_bytes(L.gu_type, L.d_type, 4, gg), vo.smem_sm, vo.reserved);
    if (vo.on && !tm_set) tm = strata::kernels::i8_tile_volta(tm, avg, h_ok);   // the tensor-core form from kI8hMinAvg entries an expert (i8_expert_rule.hpp)
    const size_t smem_limit = i8_smem_limit();   // a tile that does not fit the device's shared memory per block falls to the next smaller one
    while (tm > 2 && i8_smem_bytes(L.gu_type, L.d_type, tm, gg) > smem_limit) tm = tm == 8 || tm == 5 ? 4 : tm - 1;
    const int bm = tm == 8 ? 128 : tm == 5 ? 64 : 16 * tm;
    i8_tiles_kernel<<<1, 256, 0, s>>>(grp_start, n_groups, bm, tile_off);
    check("native_expert_i8/tiles");
    const int i8_bisect = i8_env_int("STRATA_I8_BISECT", 0);
    I8Args a{grp_ptr, grp_start, n_groups, tile_off, ent_tok, ent_dst, (const block_q8_1*) x_q8_1, hq, out, L,
             cap_entries / bm + cap_groups, i8_bisect, i8_n8_takes(i8_switch_parse(std::getenv("STRATA_I8_N8")), tm), gg};   // 8-entry slices: tile 2 by default, 2-4 with STRATA_I8_N8=1, none with 0 (kept dynamic for native_i8_parity)
    switch (L.gu_type) {
        case 16: i8_launch<16, true>(tm, a, s); break;
        case 17: i8_launch<17, true>(tm, a, s); break;
        case 18: i8_launch<18, true>(tm, a, s); break;
        case 21: i8_launch<21, true>(tm, a, s); break;
        case 23: i8_launch<23, true>(tm, a, s); break;
        case 29: i8_launch<29, true>(tm, a, s); break;
        case 42: i8_launch<42, true>(tm, a, s); break;
        case 12: i8_launch<12, true>(tm, a, s); break;
        case 13: i8_launch<13, true>(tm, a, s); break;
        case 14: i8_launch<14, true>(tm, a, s); break;
        case 8: i8_launch<8, true>(tm, a, s); break;
        default: i8_launch<22, true>(tm, a, s); break;
    }
    check("native_expert_i8/gu");
    if (L.d_type == 20) i8_launch<20, false>(tm, a, s);
    else if (L.d_type == 6) i8_launch<6, false>(tm, a, s);
    else if (L.d_type == 8) i8_launch<8, false>(tm, a, s);
    else if (L.d_type == 7) i8_launch<7, false>(tm, a, s);
    else if (L.d_type == 13) i8_launch<13, false>(tm, a, s);
    else if (L.d_type == 14) i8_launch<14, false>(tm, a, s);
    else if (L.d_type == 16) i8_launch<16, false>(tm, a, s);   // PR #8473: opt-in i-quant downs (STRATA_I8_IQ_DOWN=1)
    else if (L.d_type == 17) i8_launch<17, false>(tm, a, s);
    else if (L.d_type == 18) i8_launch<18, false>(tm, a, s);
    else if (L.d_type == 21) i8_launch<21, false>(tm, a, s);
    else if (L.d_type == 22) i8_launch<22, false>(tm, a, s);
    else if (L.d_type == 23) i8_launch<23, false>(tm, a, s);
    else i8_launch<42, false>(tm, a, s);
    check("native_expert_i8/down");
}

