// Included by q36_engine.cu inside anonymous namespace (after q36_engine_kernels_attn.cuh).
// Dual-backend sequence, routing, and GDN kernels: RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 / HIP) + CUDA (sm_86+).

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void __launch_bounds__(kThreads, 2) k_group(const int32_t* __restrict__ ids, int n_ent, int K_, int n_expert, const uint8_t* __restrict__ blobs, unsigned long long blob,
                        unsigned long long* __restrict__ grp_ptr, int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst,
                        int32_t* __restrict__ ent_tok) {
    __shared__ int cnt[512], off[512];
    if (n_expert <= 0 || n_expert > 512 || K_ <= 0) {
        if (threadIdx.x == 0) { grp_start[0] = 0; *n_groups = 0; }
        return;
    }
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    q36_lds_barrier();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) {
        const int ex = ids[e];
        if (ex >= 0 && ex < n_expert) atomicAdd(&cnt[ex], 1);
    }
    q36_lds_barrier();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int ex = ids[e];
            if (ex < 0 || ex >= n_expert) continue;
            const int p = off[ex]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void __launch_bounds__(kThreads, 2) k_group_hy(const int32_t* __restrict__ ids, int n_ent, int K_, int n_expert, const int32_t* __restrict__ slot_of,
                           const uint8_t* __restrict__ blobs, unsigned long long blob, unsigned long long* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                           int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    __shared__ int cnt[512], off[512];
    if (n_expert <= 0 || n_expert > 512 || K_ <= 0) {
        if (threadIdx.x == 0) { grp_start[0] = 0; *n_groups = 0; }
        return;
    }
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    q36_lds_barrier();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) {
        const int ex = ids[e];
        if (ex >= 0 && ex < n_expert && slot_of[ex] >= 0) atomicAdd(&cnt[ex], 1);
    }
    q36_lds_barrier();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int ex = ids[e];
            if (ex < 0 || ex >= n_expert || slot_of[ex] < 0) continue;
            const int p = off[ex]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void __launch_bounds__(kThreads, 4) k_merge_cpu(float* __restrict__ parts, const float* __restrict__ cpu, const int32_t* __restrict__ miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    float* dst = parts + (size_t) e * n;
    const float* src = cpu + (size_t) e * n;
    if ((n & 3) == 0 && (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u)) {
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
}
/// The prompt attention's FP16 operands: cells [0, P) of each KV head's K / V (cache rows ctx apart) into compact
/// [kvh][P][HD] halves.  grid1(HKV * P * HD).
__global__ void __launch_bounds__(kThreads, 4) k_kv_f16(const float* __restrict__ kc, const float* __restrict__ vc, __half* __restrict__ k16, __half* __restrict__ v16, int ctx, int P, int HD, int HKV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const size_t src = (size_t) kvh * ctx * HD + rest;
    k16[i] = __float2half(kc[src]);
    v16[i] = __float2half(vc[src]);
}
/// k_kv_f16's source with the cache in INT8 (--kv int8): compact [kvh][P][HD] halves, dequantised on the way (the
/// prompt attention keeps its FP16 operands, so only this copy knows the width).
__global__ void __launch_bounds__(kThreads, 4) k_kv_i8_f16(const int8_t* __restrict__ kc, const int8_t* __restrict__ vc, const float* __restrict__ ksc, const float* __restrict__ vsc, __half* __restrict__ k16,
                            __half* __restrict__ v16, int ctx, int P, int HD, int HKV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const size_t src = (size_t) kvh * ctx * HD + rest;
    const size_t sl = (size_t) kvh * ctx + (size_t) (rest / HD);
    k16[i] = __float2half((float) kc[src] * ksc[sl]);
    v16[i] = __float2half((float) vc[src] * vsc[sl]);
}
/// k_kv_f16's source with the cache in 4 bits (--kv fp4): compact [kvh][P][HD] halves, dequantised on the way.
__global__ void __launch_bounds__(256, 2) k_kv_q4_f16(const int8_t* __restrict__ kc, const int8_t* __restrict__ vc, const __half* __restrict__ ksc, const __half* __restrict__ vsc, __half* __restrict__ k16,
                            __half* __restrict__ v16, int ctx, int P, int HD, int HKV) {
    // one block per (KV head, cell): the codes are dequantised into shared, rotated back out of the Hadamard basis
    // the store put them in, and written out.  The prompt path's GEMMs then see plain unrotated operands.
    __shared__ float kb[256], vb[256];
    if (HD != 256 || P <= 0 || HKV <= 0 || (int64_t) blockIdx.x >= (int64_t) HKV * (int64_t) P) return;   // the rotation is 256 points (the q36 geometry's head_dim)
    const int cell = (int) (blockIdx.x % P), kvh = (int) (blockIdx.x / P);
    const int d = (int) threadIdx.x;
    const size_t src = ((size_t) kvh * ctx + (size_t) cell) * (size_t) HD;
    const int kby = (int) (unsigned char) kc[src / 2 + (size_t) (d >> 1)];
    const int vby = (int) (unsigned char) vc[src / 2 + (size_t) (d >> 1)];
    int kn = (kby >> ((d & 1) * 4)) & 0xF, vn = (vby >> ((d & 1) * 4)) & 0xF;
    if (kn > 7) kn -= 16;
    if (vn > 7) vn -= 16;
    const size_t sl = ((size_t) kvh * ctx + (size_t) cell) * (size_t) (HD / 32) + (size_t) (d >> 5);
    kb[d] = (float) kn * __half2float(ksc[sl]);
    vb[d] = (float) vn * __half2float(vsc[sl]);
    fwht256_row(kb);
    fwht256_row(vb);
    const int64_t o = ((int64_t) kvh * P + cell) * HD + d;
    k16[o] = __float2half(kb[d]);
    v16[o] = __float2half(vb[d]);
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
__global__ void __launch_bounds__(kThreads, 4) k_attn_softmax16(const float* __restrict__ S, __half* __restrict__ S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads / 32];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    const bool valid_mx = isfinite(mx);
    float sum = 0.f;
    if (valid_mx) {
        for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    }
    sum = block_sum(sum, sh);
    const float inv = (valid_mx && sum > 0.f && isfinite(sum)) ? (1.0f / sum) : 0.f;
    for (int p = threadIdx.x; p < P; p += blockDim.x)
        out[p] = __float2half((p < n && inv > 0.f) ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void __launch_bounds__(kThreads, 4) k_gate_mul(float* __restrict__ att, const float* __restrict__ gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
__global__ void __launch_bounds__(kThreads, 4) k_put_rows(float* __restrict__ x, const float* __restrict__ img, const int32_t* __restrict__ map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    float* dst = x + (size_t) r * n;
    const float* src = img + (size_t) m * n;
    if ((n & 3) == 0 && (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u)) {
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void __launch_bounds__(kThreads, 4) k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void __launch_bounds__(32, 1) k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void __launch_bounds__(kThreads, 4) k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent || K_ <= 0) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

// Dual-backend argmax butterfly step (preserves lowest-id tie-break): RDNA3 Wave32 DPP/permlanex16 + CUDA __shfl_xor_sync.
template <int O>
__device__ __forceinline__ void q36_argmax_xor(float& v, int& id) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    const int vi = __float_as_int(v);
    float ov;
    int oi;
    if constexpr (O == 16) {
        ov = __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false));
        oi = __builtin_amdgcn_permlanex16(id, id, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        ov = __int_as_float(__builtin_amdgcn_mov_dpp(vi, 0x160 | O, 0xF, 0xF, false));
        oi = __builtin_amdgcn_mov_dpp(id, 0x160 | O, 0xF, 0xF, false);
    }
#else
    const float ov = __shfl_xor_sync(kQ36WarpMask, v, O);
    const int oi = __shfl_xor_sync(kQ36WarpMask, id, O);
#endif
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
/// RX 7800 XT Wave32 DPP reduction / CUDA warp-shuffle reduction + 1 LDS barrier (8-wave merge in wave 0).
__global__ void __launch_bounds__(kThreads, 4) k_argmax(const float* __restrict__ x, int n, int32_t* __restrict__ out, float* __restrict__ pv, int32_t* __restrict__ pi, bool stage2) {
    __shared__ float bv[kThreads / 32];
    __shared__ int bi[kThreads / 32];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v || (x[i] == v && i < id)) { v = x[i]; id = i; }
    }
    q36_argmax_xor<16>(v, id);
    q36_argmax_xor<8>(v, id);
    q36_argmax_xor<4>(v, id);
    q36_argmax_xor<2>(v, id);
    q36_argmax_xor<1>(v, id);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    if (lane == 0) {
        bv[wave] = v;
        bi[wave] = id;
    }
    q36_lds_barrier();
    if (wave == 0) {
        const int nwaves = blockDim.x >> 5;
        v = lane < nwaves ? bv[lane] : -INFINITY;
        id = lane < nwaves ? bi[lane] : 0x7fffffff;
        q36_argmax_xor<4>(v, id);
        q36_argmax_xor<2>(v, id);
        q36_argmax_xor<1>(v, id);
        if (lane == 0) {
            if (stage2) *out = (id == 0x7fffffff && n > 0) ? 0 : id;
            else { pv[blockIdx.x] = v; pi[blockIdx.x] = id; }
        }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256, 2) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        q36_lds_barrier();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        q36_lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void __launch_bounds__(kThreads, 4) k_sum_splits(const float* __restrict__ part, float* __restrict__ out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void __launch_bounds__(kThreads, 4) k_to_f16(const float* __restrict__ x, __half* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128, 4) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    if ((int) blockIdx.x * 128 >= C) return;
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        if (t_first >= T) return;
        t_end = min(T, t_first + kConvTile);
        const float old3[3] = {v0, v1, v2};
        if (t_first == 0 && write) {
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = (t_first >= 3) ? qkv[(size_t) (t_first - 3) * C + c] : old3[t_first];
            v1 = (t_first >= 2) ? qkv[(size_t) (t_first - 2) * C + c] : old3[t_first + 1];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            sq = q36_warp_sum_f32(sq);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            q36_lds_barrier();
            const float ss = part[0] + part[1] + part[2] + part[3];
            q36_lds_barrier();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512, 1) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[4];   // only rg == 0 (waves 0..3) produces non-zero sq_part
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        q36_lds_barrier();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        q36_lds_barrier();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        q36_lds_barrier();
        float oc = 0.0f;
        if (rg == 0) {
            constexpr float kInvSqrtS = 0.08838834764831845f;   // 1 / sqrt(128)
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * kInvSqrtS;
            const float sq_part = q36_warp_sum_f32(oc * oc);
            if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        }
        q36_lds_barrier();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        }
        q36_lds_barrier();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512, 1) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        q36_lds_barrier();
        if (t > 0 && rg == 0) {   // token t - 1's output
            constexpr float kInvSqrtS = 0.08838834764831845f;   // 1 / sqrt(128)
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * kInvSqrtS;
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        q36_lds_barrier();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    q36_lds_barrier();
    if (T > 0 && rg == 0) {   // the last token's output
        constexpr float kInvSqrtS = 0.08838834764831845f;   // 1 / sqrt(128)
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * kInvSqrtS;
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128, 4) k_gdn_norm(const float* __restrict__ o_raw, const float* __restrict__ z, const float* __restrict__ gamma, float eps,
                                                  float* __restrict__ y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    sq = q36_warp_sum_f32(sq);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    q36_lds_barrier();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zz / (1.0f + __expf(-zz)));
}
