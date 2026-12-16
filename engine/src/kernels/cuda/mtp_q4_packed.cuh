// Included in native_mmvq.cu inside strata::kernels, HIP only.
namespace mtp_q4_packed {
namespace {

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

inline bool nt_load_enabled() {
    if (const char* v = std::getenv("STRATA_MTP_Q4_PACKED_NT"); v != nullptr && *v != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

inline bool two_row_enabled() {
    if (const char* v = std::getenv("STRATA_MTP_Q4_PACKED_2ROW"); v != nullptr && *v != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

template <bool NT>
__device__ __forceinline__ uint4 load_u32x4(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    if constexpr (NT) {
        const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return *p;
}

template <bool NT>
__device__ __forceinline__ void load_scales4(const void* p, float (&sc)[4]) {
    uint64_t raw;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    if constexpr (NT) {
        raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
    } else {
        raw = *reinterpret_cast<const uint64_t*>(p);
    }
#else
    raw = *reinterpret_cast<const uint64_t*>(p);
#endif
    half2 h01, h23;
    const uint32_t lo = static_cast<uint32_t>(raw);
    const uint32_t hi = static_cast<uint32_t>(raw >> 32);
    __builtin_memcpy(&h01, &lo, sizeof(h01));
    __builtin_memcpy(&h23, &hi, sizeof(h23));
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    sc[0] = f01.x;
    sc[1] = f01.y;
    sc[2] = f23.x;
    sc[3] = f23.y;
}

// Compute one packed row dot-product using register-cached Q8_1 activations.
// Preserves the exact 2048-wide single-column Q4_0 VDR=2 correction and reduction order.
template <bool NT>
__device__ __forceinline__ float dot_packed_row(const uint8_t* __restrict__ base,
                                                int lane, int b,
                                                const int (&u0)[4], const int (&u1)[4],
                                                const int (&u4)[4], const int (&u5)[4],
                                                const float2 (&ds)[4]) {
    const auto* q = reinterpret_cast<const uint4*>(base) + lane;
    const uint4 q01 = load_u32x4<NT>(q + 0);
    const uint4 q23 = load_u32x4<NT>(q + 32);
    const uint32_t words[8] = {q01.x, q01.y, q01.z, q01.w, q23.x, q23.y, q23.z, q23.w};
    float sc[4];
    load_scales4<NT>(base + 1024 + 8 * b, sc);
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int sumi = 0;
        const uint32_t v0 = words[2 * g + 0];
        sumi = mmvq_dp4a(v0 & 0x0f0f0f0fu, u0[g], sumi);
        sumi = mmvq_dp4a((v0 >> 4) & 0x0f0f0f0fu, u4[g], sumi);
        const uint32_t v1 = words[2 * g + 1];
        sumi = mmvq_dp4a(v1 & 0x0f0f0f0fu, u1[g], sumi);
        sumi = mmvq_dp4a((v1 >> 4) & 0x0f0f0f0fu, u5[g], sumi);
        // In the reference each partial is rounded before going through LDS.
        // Explicit +0 matches tmp=0 in each reference wave and prevents
        // HIP fast contraction of the scale multiply into the next add.
        const float term = __builtin_fmaf(sc[g], sumi * ds[g].x - 4.0f * ds[g].y, 0.0f);
        acc += term;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void load_q81_groups(const Q81Block* __restrict__ xb, int iqs,
                                                int (&u0)[4], int (&u1)[4],
                                                int (&u4)[4], int (&u5)[4],
                                                float2 (&ds)[4]) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const auto& act = xb[g * 16];
        const auto* u = reinterpret_cast<const int*>(act.qs) + iqs;
        u0[g] = u[0];
        u1[g] = u[1];
        u4[g] = u[4];
        u5[g] = u[5];
        ds[g] = __half22float2(act.ds);
    }
}

// One Wave32 per draft token row (fallback / A/B baseline with NT + vectorized scales).
template <bool NT>
__launch_bounds__(128, 4)
__global__ void native_q4_0_packed_mtp_1row_kernel(const uint8_t* __restrict__ packed,
                                                   const Q81Block* __restrict__ x,
                                                   float* __restrict__ y, int rows) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= rows) return;
    const int lane = int(threadIdx.x), b = lane >> 1, iqs = (lane & 1) << 1;
    int u0[4], u1[4], u4[4], u5[4];
    float2 ds[4];
    load_q81_groups(x + std::size_t(blockIdx.y) * blocks + b, iqs, u0, u1, u4, u5, ds);
    const float acc = dot_packed_row<NT>(packed + std::size_t(row) * row_bytes, lane, b, u0, u1, u4, u5, ds);
    if (lane == 0) y[std::size_t(blockIdx.y) * rows + row] = acc;
}

// Two rows per Wave32: caches Q8_1 activations in VGPRs once and reuses across 2 consecutive rows.
template <bool NT>
__launch_bounds__(128, 4)
__global__ void native_q4_0_packed_mtp_2row_kernel(const uint8_t* __restrict__ packed,
                                                   const Q81Block* __restrict__ x,
                                                   float* __restrict__ y, int rows) {
    const int row0 = (int(blockIdx.x) * 4 + int(threadIdx.y)) * 2;
    if (row0 >= rows) return;
    const int lane = int(threadIdx.x), b = lane >> 1, iqs = (lane & 1) << 1;
    int u0[4], u1[4], u4[4], u5[4];
    float2 ds[4];
    load_q81_groups(x + std::size_t(blockIdx.y) * blocks + b, iqs, u0, u1, u4, u5, ds);
    const float acc0 = dot_packed_row<NT>(packed + std::size_t(row0) * row_bytes, lane, b, u0, u1, u4, u5, ds);
    if (lane == 0) y[std::size_t(blockIdx.y) * rows + row0] = acc0;
    const int row1 = row0 + 1;
    if (row1 < rows) {
        const float acc1 = dot_packed_row<NT>(packed + std::size_t(row1) * row_bytes, lane, b, u0, u1, u4, u5, ds);
        if (lane == 0) y[std::size_t(blockIdx.y) * rows + row1] = acc1;
    }
}

// Fused Q4_0 packed draft-head projection + online argmax + top-1 softmax probability.
// Reuses DraftHead2Row-compatible 64-slot scratch (768 B/col), zero atomics, zero head_logits_ traffic.
constexpr int kPackedArgMaxBlocks = 64;

struct PackedArgRow {
    float max_val[kPackedArgMaxBlocks];
    int32_t max_idx[kPackedArgMaxBlocks];
    float sum_exp[kPackedArgMaxBlocks];
};

__device__ __forceinline__ void packed_arg_combine(float& bv, int32_t& bi, float& bs,
                                                   float ov, int32_t oi, float os, int32_t none) {
    if (oi >= none || isnan(ov)) return;
    if (bi >= none || isnan(bv)) {
        bv = ov;
        bi = oi;
        bs = os;
        return;
    }
    if (ov > bv) {
        bs = bs * __expf(bv - ov) + os;
        bv = ov;
        bi = oi;
    } else if (bv > ov) {
        bs = bs + os * __expf(ov - bv);
    } else {
        bs = bs + os;
        if (oi < bi) bi = oi;
    }
}

template<bool NeedProb>
__device__ __forceinline__ void packed_arg_selected(float& bv, int32_t& bi, float& bs,
                                                   float ov, int32_t oi, float os, int32_t none) {
    if constexpr (NeedProb) {
        packed_arg_combine(bv, bi, bs, ov, oi, os, none);
    } else if (better_id(bv, bi, ov, oi, none)) {
        bv = ov;
        bi = oi;
    }
}

template <int kMaxOff = 16, bool NeedProb = true>
__device__ __forceinline__ void packed_arg_warp_reduce(float& bv, int32_t& bi, float& bs, int32_t none) {
    if constexpr (kMaxOff >= 16) {
        packed_arg_selected<NeedProb>(bv, bi, bs,
                           mmvq_shfl_xor_f32<16>(bv),
                           static_cast<int32_t>(mmvq_shfl_xor_u32<16>(static_cast<unsigned int>(bi))),
                           mmvq_shfl_xor_f32<16>(bs), none);
    }
    if constexpr (kMaxOff >= 8) {
        packed_arg_selected<NeedProb>(bv, bi, bs,
                           mmvq_shfl_xor_f32<8>(bv),
                           static_cast<int32_t>(mmvq_shfl_xor_u32<8>(static_cast<unsigned int>(bi))),
                           mmvq_shfl_xor_f32<8>(bs), none);
    }
    if constexpr (kMaxOff >= 4) {
        packed_arg_selected<NeedProb>(bv, bi, bs,
                           mmvq_shfl_xor_f32<4>(bv),
                           static_cast<int32_t>(mmvq_shfl_xor_u32<4>(static_cast<unsigned int>(bi))),
                           mmvq_shfl_xor_f32<4>(bs), none);
    }
    if constexpr (kMaxOff >= 2) {
        packed_arg_selected<NeedProb>(bv, bi, bs,
                           mmvq_shfl_xor_f32<2>(bv),
                           static_cast<int32_t>(mmvq_shfl_xor_u32<2>(static_cast<unsigned int>(bi))),
                           mmvq_shfl_xor_f32<2>(bs), none);
    }
    if constexpr (kMaxOff >= 1) {
        packed_arg_selected<NeedProb>(bv, bi, bs,
                           mmvq_shfl_xor_f32<1>(bv),
                           static_cast<int32_t>(mmvq_shfl_xor_u32<1>(static_cast<unsigned int>(bi))),
                           mmvq_shfl_xor_f32<1>(bs), none);
    }
}

template <bool NT, bool NeedProb>
__launch_bounds__(256, 2)
__global__ void native_q4_0_packed_mtp_argmax_pass1_kernel(const uint8_t* __restrict__ packed,
                                                           const Q81Block* __restrict__ x,
                                                           int rows, PackedArgRow* __restrict__ scratch) {
    constexpr int kWarps = 8;
    __shared__ __align__(16) float sm[kWarps];
    __shared__ __align__(16) int32_t si[kWarps];
    __shared__ __align__(16) float ss[kWarps];

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int b_idx = int(blockIdx.x);
    const int col = int(blockIdx.y);
    const int nb = int(gridDim.x);
    const int b = lane >> 1;
    const int iqs = (lane & 1) << 1;

    // Load Q8_1 activations ONCE into VGPRs for all rows visited by this persistent wave.
    int u0[4], u1[4], u4[4], u5[4];
    float2 ds[4];
    load_q81_groups(x + std::size_t(col) * blocks + b, iqs, u0, u1, u4, u5, ds);

    float bv = __int_as_float(0xff800000);  // -inf
    int32_t bi = rows;
    float bs = 0.0f;

    const int stride = nb * kWarps;
    for (int row = b_idx * kWarps + warp; row < rows; row += stride) {
        const float val = dot_packed_row<NT>(packed + std::size_t(row) * row_bytes, lane, b, u0, u1, u4, u5, ds);
        if (lane == 0) {
            if constexpr (!NeedProb) {
                if (better_id(bv, bi, val, row, rows)) {
                    bv = val;
                    bi = row;
                }
            } else if (val > bv) {
                bs = (bi < rows) ? (bs * __expf(bv - val) + 1.0f) : 1.0f;
                bv = val;
                bi = row;
            } else if (val < bv) {
                bs += __expf(val - bv);
            } else if (val == bv) {
                if (bi < rows) {
                    bs += 1.0f;
                    if (row < bi) bi = row;
                } else {
                    bv = val;
                    bi = row;
                    bs = 1.0f;
                }
            }
        }
    }

    if (lane == 0) {
        sm[warp] = bv;
        si[warp] = bi;
        if constexpr (NeedProb) ss[warp] = bs;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kWarps) ? sm[lane] : __int_as_float(0xff800000);
        int32_t wi = (lane < kWarps) ? si[lane] : rows;
        float ws = 0.0f;
        if constexpr (NeedProb) ws = (lane < kWarps) ? ss[lane] : 0.0f;
        packed_arg_warp_reduce<4, NeedProb>(wv, wi, ws, rows);
        if (lane == 0) {
            scratch[col].max_val[b_idx] = wv;
            scratch[col].max_idx[b_idx] = wi;
            if constexpr (NeedProb) scratch[col].sum_exp[b_idx] = ws;
        }
    }
}

template<bool NeedProb>
__launch_bounds__(32)
__global__ void native_q4_0_packed_mtp_argmax_pass2_kernel(const PackedArgRow* __restrict__ scratch,
                                                           int nb, int rows,
                                                           const int32_t* __restrict__ dvocab,
                                                           int32_t* __restrict__ out_ids,
                                                           float* __restrict__ out_probs) {
    const int col = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const PackedArgRow& r = scratch[col];

    float bv = __int_as_float(0xff800000);
    int32_t bi = rows;
    float bs = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        packed_arg_selected<NeedProb>(bv, bi, bs, r.max_val[i], r.max_idx[i], NeedProb ? r.sum_exp[i] : 0.0f, rows);
    }
    packed_arg_warp_reduce<16, NeedProb>(bv, bi, bs, rows);
    if (lane == 0) {
        const int32_t idx = (bi >= 0 && bi < rows) ? bi : 0;
        out_ids[col] = (dvocab != nullptr) ? dvocab[idx] : idx;
        if (NeedProb && out_probs != nullptr) {
            const float p = (bi < rows && bs > 0.0f && isfinite(bs)) ? (1.0f / bs) : 0.0f;
            out_probs[col] = isfinite(p) ? p : 0.0f;
        }
    }
}

// The fused pass ties an entire 95K projection to 512 waves. Keep reuse of
// Q8_1 across a short tile, but let the projection saturate the device
// independently of the softmax grid. No changes to the dot or its FP order.
template <bool NT>
__launch_bounds__(128, 4)
__global__ void packed_mtp_tile_kernel(const uint8_t* __restrict__ packed, const Q81Block* __restrict__ x,
                                       int rows, float* __restrict__ logits) {
    const int first = (int(blockIdx.x) * tile_waves + int(threadIdx.y)) * tile_rows;
    if (first >= rows) return;
    const int lane = int(threadIdx.x), b = lane >> 1, iqs = (lane & 1) << 1;
    int u0[4], u1[4], u4[4], u5[4];
    float2 ds[4];
    load_q81_groups(x + b, iqs, u0, u1, u4, u5, ds);
#pragma unroll 2
    for (int j = 0; j < tile_rows; ++j) {
        const int row = first + j;
        if (row >= rows) break;
        const float v = dot_packed_row<NT>(packed + std::size_t(row) * row_bytes, lane, b, u0, u1, u4, u5, ds);
        if (lane == 0) logits[row] = v;
    }
}

// Thread i replaces persistent wave i, with exactly its sequential row order.
// The 4/2/1 butterfly never crosses an eight-lane boundary. Its 64 results
// enter the same 32-way final reduction as the two-pass fused implementation.
__launch_bounds__(512)
__global__ void packed_mtp_ordered_kernel(const float* __restrict__ logits, int rows,
                                          const int32_t* __restrict__ dvocab, int32_t* __restrict__ out_ids,
                                          float* __restrict__ out_probs) {
    static_assert(ordered_chains == kPackedArgMaxBlocks * 8 && ordered_chain_width == 8);
    __shared__ PackedArgRow r;
    const int tid = int(threadIdx.x);
    float bv = __int_as_float(0xff800000);
    int32_t bi = rows;
    float bs = 0.0f;
#pragma unroll 4
    for (int row = tid; row < rows; row += ordered_chains)
        packed_arg_combine(bv, bi, bs, logits[row], row, 1.0f, rows);
    packed_arg_warp_reduce<4>(bv, bi, bs, rows);
    if (tid % ordered_chain_width == 0) {
        const int i = tid / ordered_chain_width;
        r.max_val[i] = bv;
        r.max_idx[i] = bi;
        r.sum_exp[i] = bs;
    }
    __syncthreads();
    if (tid < 32) {
        bv = r.max_val[tid];
        bi = r.max_idx[tid];
        bs = r.sum_exp[tid];
        packed_arg_combine(bv, bi, bs, r.max_val[tid + 32], r.max_idx[tid + 32], r.sum_exp[tid + 32], rows);
        packed_arg_warp_reduce<16>(bv, bi, bs, rows);
        if (tid == 0) {
            const int32_t idx = (bi >= 0 && bi < rows) ? bi : 0;
            out_ids[0] = dvocab ? dvocab[idx] : idx;
            if (out_probs) {
                const float p = (bi < rows && bs > 0.0f && isfinite(bs)) ? (1.0f / bs) : 0.0f;
                out_probs[0] = isfinite(p) ? p : 0.0f;
            }
        }
    }
}

}  // namespace

void project(const uint8_t* packed, const void* xq, float* y, int rows, int cols, void* stream) {
    validate_shape(width, cols, 32);
    if (rows <= 0 || cols > 65535) throw std::invalid_argument("invalid packed MTP head shape");
    if (!packed || reinterpret_cast<std::uintptr_t>(packed) % 16)
        throw std::invalid_argument("packed MTP weights must be 16-byte aligned");
    validate_pointer(xq);
    validate_pointer(y);
    validate_stream(stream);
    const bool use_nt = nt_load_enabled();
    const bool use_2row = two_row_enabled() && rows >= 2;
    auto cs = static_cast<cudaStream_t>(stream);
    const auto* xq_ptr = static_cast<const Q81Block*>(xq);
    if (use_2row) {
        const dim3 grid((unsigned(rows) + 7u) / 8u, unsigned(cols));
        if (use_nt) {
            native_q4_0_packed_mtp_2row_kernel<true><<<grid, dim3(32, 4), 0, cs>>>(packed, xq_ptr, y, rows);
        } else {
            native_q4_0_packed_mtp_2row_kernel<false><<<grid, dim3(32, 4), 0, cs>>>(packed, xq_ptr, y, rows);
        }
    } else {
        const dim3 grid((unsigned(rows) + 3u) / 4u, unsigned(cols));
        if (use_nt) {
            native_q4_0_packed_mtp_1row_kernel<true><<<grid, dim3(32, 4), 0, cs>>>(packed, xq_ptr, y, rows);
        } else {
            native_q4_0_packed_mtp_1row_kernel<false><<<grid, dim3(32, 4), 0, cs>>>(packed, xq_ptr, y, rows);
        }
    }
    launch_check();
}

void project_argmax_prob(const uint8_t* packed, const void* xq, int rows, int cols,
                         const int32_t* dvocab, void* scratch, int32_t* out_ids,
                         float* out_probs, void* stream) {
    validate_shape(width, cols, 32);
    if (rows <= 0 || rows > INT32_MAX - ordered_chains || cols > 65535) throw std::invalid_argument("invalid packed MTP head shape");
    if (!packed || reinterpret_cast<std::uintptr_t>(packed) % 16)
        throw std::invalid_argument("packed MTP weights must be 16-byte aligned");
    validate_pointer(xq);
    validate_pointer(scratch);
    validate_pointer(out_ids);
    validate_stream(stream);
    const bool use_nt = nt_load_enabled();
    const int nb = std::min(kPackedArgMaxBlocks, std::max(1, (rows + 7) / 8));
    auto cs = static_cast<cudaStream_t>(stream);
    const auto* xq_ptr = static_cast<const Q81Block*>(xq);
    auto* sc_ptr = static_cast<PackedArgRow*>(scratch);
    const dim3 grid{static_cast<unsigned>(nb), static_cast<unsigned>(cols)};
    auto launch = [&]<bool NeedProb>() {
        if (use_nt) {
            native_q4_0_packed_mtp_argmax_pass1_kernel<true, NeedProb><<<grid, dim3(32, 8), 0, cs>>>(packed, xq_ptr, rows, sc_ptr);
        } else {
            native_q4_0_packed_mtp_argmax_pass1_kernel<false, NeedProb><<<grid, dim3(32, 8), 0, cs>>>(packed, xq_ptr, rows, sc_ptr);
        }
        launch_check();
        native_q4_0_packed_mtp_argmax_pass2_kernel<NeedProb><<<unsigned(cols), 32, 0, cs>>>(sc_ptr, nb, rows, dvocab, out_ids, out_probs);
        launch_check();
    };
    if (out_probs) launch.template operator()<true>();
    else launch.template operator()<false>();
}

void project_ordered_argmax_prob(const uint8_t* packed, const void* xq, int rows,
                                 const int32_t* dvocab, float* logits, int32_t* out_ids,
                                 float* out_probs, void* stream) {
    if (!ordered_shape(rows, 1)) throw std::invalid_argument("invalid ordered MTP head shape");
    if (!packed || reinterpret_cast<std::uintptr_t>(packed) % 16)
        throw std::invalid_argument("packed MTP weights must be 16-byte aligned");
    validate_pointer(xq);
    validate_pointer(logits);
    validate_pointer(out_ids);
    validate_stream(stream);
    auto cs = static_cast<cudaStream_t>(stream);
    const auto* xq_ptr = static_cast<const Q81Block*>(xq);
    const dim3 threads(32, tile_waves);
    const unsigned grid = ordered_blocks(rows);
    if (nt_load_enabled())
        packed_mtp_tile_kernel<true><<<grid, threads, 0, cs>>>(packed, xq_ptr, rows, logits);
    else
        packed_mtp_tile_kernel<false><<<grid, threads, 0, cs>>>(packed, xq_ptr, rows, logits);
    launch_check();
    packed_mtp_ordered_kernel<<<1, ordered_chains, 0, cs>>>(logits, rows, dvocab, out_ids, out_probs);
    launch_check();
}

}  // namespace mtp_q4_packed
