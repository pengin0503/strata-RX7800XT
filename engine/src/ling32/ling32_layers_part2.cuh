// src/ling32/ling32_layers_part2.cuh - MLA, ALF-LB / fused router, and SwiGLU kernels.
// Included inside the anonymous namespace of engine/src/ling32/ling32_layers.cu.
#pragma once

// ============================================================================================ MLA
// angle of rotary pair j at `pos`: double precision by default (the angle reduced to [0, 2 pi) before the float sin / cos); rope_f32 = what a float32 framework
// does (inv_freq and pos * inv_freq in float32), to compare with a float32 reference
__device__ __forceinline__ void rope_pair(double theta, int j, int rope, double pos, float& c, float& s, int rope_f32 = 0) {
    if (rope_f32) {
        const float inv = 1.0f / powf(static_cast<float>(theta), static_cast<float>(2 * j) / static_cast<float>(rope));
        sincosf(static_cast<float>(pos) * inv, &s, &c);
        return;
    }
    const double inv = pow(theta, -2.0 * j / static_cast<double>(rope));
    double a = fmod(pos * inv, 6.283185307179586);
    sincosf(static_cast<float>(a), &s, &c);
}
// latent cache element access: fp16 (default) or fp32
__device__ __forceinline__ float ldc(const void* c, size_t i, int f32) { return f32 ? static_cast<const float*>(c)[i] : __half2float(static_cast<const __half*>(c)[i]); }
__device__ __forceinline__ void stc(void* c, size_t i, float v, int f32) {
    if (f32) static_cast<float*>(c)[i] = v; else static_cast<__half*>(c)[i] = __float2half(v);
}

// ---- latent cache precision: bf16 rounding and Q8_0-style block quantisation (32 values, one per lane of a warp; fp16 scale = amax / qmax)
__device__ __forceinline__ float bf16_round(float x) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;
    b += 0x7fffu + ((b >> 16) & 1u);
    return __uint_as_float(b & 0xffff0000u);
}
__device__ __forceinline__ float blk_quant(float x, int qmax, int& qi, __half& sc_h) {
    float am = fabsf(x);
    am = warp_max(am);
    sc_h = __float2half_rn(am / static_cast<float>(qmax));
    const float d = __half2float(sc_h);
    qi = d > 0.0f ? static_cast<int>(fminf(fmaxf(rintf(x / d), -static_cast<float>(qmax)), static_cast<float>(qmax))) : 0;
    return static_cast<float>(qi) * d;
}
// the rope key: study rounding of an fp32 cache (emul_pe: 1 fp16, 3 bf16)
__device__ __forceinline__ float pe_round(float v, int emul) { return emul == 1 ? __half2float(__float2half_rn(v)) : emul == 3 ? bf16_round(v) : v; }

// per token: c_lat = RMSNorm(ckv[:kv_lora]) * ln -> cache; k_pe = rope(ckv[kv_lora:]) -> cache; q's rope part rotated in place.  grid N, block 256.
// fmt 0: fp32 rows [c_lat | k_pe] (optionally rounded by emul_lat / emul_pe), 1: fp16 rows, 2: Q8 planes (int8 c_lat, fp16 block scales, fp16 k_pe; see ling32_latent.hpp).
__global__ void __launch_bounds__(256) mla_prep_kernel(float* __restrict__ q, const float* __restrict__ ckv, int cs, const float* __restrict__ ln, void* __restrict__ cache, const int* __restrict__ d_pos0, int H,
                                int nope, int rope, int kv_lora, double theta, float eps, int fmt, int max_ctx, int emul_lat, int emul_pe, int rope_f32, const int* __restrict__ d_mpos, const int* __restrict__ d_rdelta) {
    const int t = blockIdx.x, pos = *d_pos0 + t, W = kv_lora + rope;
    // rotary angle position of pair j: the cache row (text), shifted by rdelta after a prompt with pictures, or the picture's own (T, H, W) triple (M-RoPE)
    const int rtext = pos + (d_rdelta ? *d_rdelta : 0);
    auto rpos = [&](int j) { return d_mpos ? d_mpos[t * 3 + (j < 24 ? (j % 2 == 0 ? 1 : 2) : 0)] : rtext; };
    if (blockIdx.y > 0) {   // blocks 1..H: the rotary part of head (blockIdx.y - 1)'s query (the pairs are independent; the arithmetic is the one of the former single-block loop)
        const int h = blockIdx.y - 1;
        float* qh = q + static_cast<size_t>(t) * H * (nope + rope) + h * (nope + rope) + nope;
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            float* p = qh + 2 * j;
            const float xe = p[0], xo = p[1];
            p[0] = xe * c - xo * s;
            p[1] = xo * c + xe * s;
        }
        return;
    }
    __shared__ float sm[40];
    const float* cr = ckv + static_cast<size_t>(t) * cs;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) ss += cr[i] * cr[i];
    ss = block_sum(ss, sm);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(kv_lora) + eps);
    const size_t cl = static_cast<size_t>(pos) * W;
    if (fmt <= 1 && emul_lat == 0 && emul_pe == 0) {   // the exact default and the fp16 cache: unchanged
        const int cache_f32 = fmt == 0;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) stc(cache, cl + i, cr[i] * r * ln[i], cache_f32);
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            stc(cache, cl + kv_lora + 2 * j, xe * c - xo * s, cache_f32);
            stc(cache, cl + kv_lora + 2 * j + 1, xo * c + xe * s, cache_f32);
        }
        return;
    }
    if (fmt == 3) {   // pre-split fp16 planes (LatentFmt::F16X2): row = [hi[W] | lo[W]], hi = fp16(x), lo = fp16((x - hi) * 2048)
        __half* row = static_cast<__half*>(cache) + static_cast<size_t>(pos) * 2 * W;
        auto put = [&](int i, float v) {
            const __half hi = __float2half_rn(v);
            row[i] = hi;
            row[W + i] = __float2half_rn((v - __half2float(hi)) * 2048.0f);
        };
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) put(i, cr[i] * r * ln[i]);
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            put(kv_lora + 2 * j, xe * c - xo * s);
            put(kv_lora + 2 * j + 1, xo * c + xe * s);
        }
        return;
    }
    if (fmt == 0 && emul_lat >= 8) {   // study: Hadamard rotation (blocks of 128 / 512) before the block quantisation; the cache holds the rotated-quantised-unrotated values (the same numbers a rotated query would see)
        __shared__ float rv[512], rsc[16];
        const int n = emul_lat == 8 ? 128 : 512, bs = emul_lat == 10 ? 128 : 32;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) rv[i] = cr[i] * r * ln[i];
        l32_lds_barrier();
        for (int pass = 0; pass < 2; ++pass) {
            for (int h = 1; h < n; h <<= 1) {   // fast Walsh-Hadamard transform, in place, 256 butterflies per stage
                const int p = threadIdx.x, b = p / (n / 2), q = p % (n / 2), i = b * n + (q / h) * 2 * h + (q % h), j = i + h;
                if (p < kv_lora / 2) { const float u = rv[i], v = rv[j]; rv[i] = u + v; rv[j] = u - v; }
                l32_lds_barrier();
            }
            const float nrm = rsqrtf(static_cast<float>(n));
            for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) rv[i] *= nrm;
            l32_lds_barrier();
            if (pass == 0) {   // quantise in the rotated domain: blocks of bs, fp16 scale amax / 127
                if (threadIdx.x < kv_lora / bs) {
                    float am = 0.0f;
                    for (int k = 0; k < bs; ++k) am = fmaxf(am, fabsf(rv[threadIdx.x * bs + k]));
                    rsc[threadIdx.x] = __half2float(__float2half_rn(am / 127.0f));
                }
                l32_lds_barrier();
                for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) {
                    const float d = rsc[i / bs];
                    rv[i] = d > 0.0f ? fminf(fmaxf(rintf(rv[i] / d), -127.0f), 127.0f) * d : 0.0f;
                }
                l32_lds_barrier();
            }
        }
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) static_cast<float*>(cache)[cl + i] = rv[i];
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            static_cast<float*>(cache)[cl + kv_lora + 2 * j] = pe_round(xe * c - xo * s, emul_pe);
            static_cast<float*>(cache)[cl + kv_lora + 2 * j + 1] = pe_round(xo * c + xe * s, emul_pe);
        }
        return;
    }
    // Q8 planes, or an fp32 cache with rounded values (study): the latent goes through blocks of 32 (one warp lane each)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int qmax_emul = emul_lat == 2 ? 127 : emul_lat == 4 ? 511 : emul_lat == 5 ? 2047 : emul_lat == 6 ? 8191 : 32767;
    for (int b = wid; b < kv_lora / 32; b += nw) {
        const int i = b * 32 + lane;
        const float v = cr[i] * r * ln[i];
        if (fmt == 2) {
            int qi;
            __half sh;
            blk_quant(v, 127, qi, sh);
            static_cast<int8_t*>(cache)[static_cast<size_t>(pos) * kv_lora + i] = static_cast<int8_t>(qi);
            if (lane == 0) reinterpret_cast<__half*>(static_cast<char*>(cache) + static_cast<size_t>(max_ctx) * kv_lora)[static_cast<size_t>(pos) * (kv_lora / 32) + b] = sh;
        } else {
            float w = v;
            if (emul_lat == 1) w = __half2float(__float2half_rn(v));
            else if (emul_lat == 3) w = bf16_round(v);
            else if (emul_lat >= 2) { int qi; __half sh; w = blk_quant(v, qmax_emul, qi, sh); }
            static_cast<float*>(cache)[cl + i] = w;
        }
    }
    for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
        float c, s;
        rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
        const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
        const float ye = xe * c - xo * s, yo = xo * c + xe * s;
        if (fmt == 2) {
            __half* pe = reinterpret_cast<__half*>(static_cast<char*>(cache) + static_cast<size_t>(max_ctx) * kv_lora + static_cast<size_t>(max_ctx) * (kv_lora / 32) * 2);
            pe[static_cast<size_t>(pos) * rope + 2 * j] = __float2half_rn(ye);
            pe[static_cast<size_t>(pos) * rope + 2 * j + 1] = __float2half_rn(yo);
        } else {
            static_cast<float*>(cache)[cl + kv_lora + 2 * j] = pe_round(ye, emul_pe);
            static_cast<float*>(cache)[cl + kv_lora + 2 * j + 1] = pe_round(yo, emul_pe);
        }
    }
}

// q_abs[t][h][k] = sum_d q_nope[t][h][d] * wk_b[h][d][k].  grid N*H, block 256
__global__ void __launch_bounds__(128) mla_qabs_kernel(const float* __restrict__ q, const uint16_t* __restrict__ wk, float* __restrict__ qabs, int H, int nope, int rope, int kv_lora) {
    const int th = blockIdx.x, h = th % H;
    extern __shared__ float qs[];
    if (((nope | rope) & 3) == 0) {
        const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(th) * (nope + rope));
        float4* qs4 = reinterpret_cast<float4*>(qs);
        for (int d = threadIdx.x; d < (nope >> 2); d += blockDim.x) qs4[d] = q4[d];
    } else {
        for (int d = threadIdx.x; d < nope; d += blockDim.x) qs[d] = q[static_cast<size_t>(th) * (nope + rope) + d];
    }
    l32_lds_barrier();
    const int k = blockIdx.y * blockDim.x + threadIdx.x;   // one output column per thread, the columns of a head split over blockIdx.y
    if (k < kv_lora) {
        float acc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < nope; ++d) acc += qs[d] * bf16f(wk[(static_cast<size_t>(h) * nope + d) * kv_lora + k]);
        qabs[static_cast<size_t>(th) * kv_lora + k] = acc;
    }
}

// absorbed attention over the latent cache (online softmax, 256 keys per step).  grid (N, H), block 256; dynamic smem (kv_lora + rope + 256) floats
constexpr int kAttBlk = 256;
__global__ void __launch_bounds__(kAttBlk) mla_attn_kernel(const float* __restrict__ qabs, const float* __restrict__ q, const void* __restrict__ cache, const int* __restrict__ d_pos0, float* __restrict__ ctx, int H,
                                int nope, int rope, int kv_lora, float scale, int cache_f32) {
    const int t = blockIdx.x, h = blockIdx.y, th = t * H + h, W = kv_lora + rope, L = *d_pos0 + t + 1;
    extern __shared__ float sh[];
    float* qa = sh;
    float* qp = sh + kv_lora;
    float* pr = sh + kv_lora + rope;
    __shared__ float sm[40];
    if (((kv_lora | nope | rope) & 3) == 0) {
        const float4* qabs4 = reinterpret_cast<const float4*>(qabs + static_cast<size_t>(th) * kv_lora);
        float4* qa4 = reinterpret_cast<float4*>(qa);
        for (int k = threadIdx.x; k < (kv_lora >> 2); k += blockDim.x) qa4[k] = qabs4[k];
        const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(th) * (nope + rope) + nope);
        float4* qp4 = reinterpret_cast<float4*>(qp);
        for (int i = threadIdx.x; i < (rope >> 2); i += blockDim.x) qp4[i] = q4[i];
    } else {
        for (int k = threadIdx.x; k < kv_lora; k += blockDim.x) qa[k] = qabs[static_cast<size_t>(th) * kv_lora + k];
        for (int i = threadIdx.x; i < rope; i += blockDim.x) qp[i] = q[static_cast<size_t>(th) * (nope + rope) + nope + i];
    }
    l32_lds_barrier();
    constexpr int kMaxAcc = 2;  // kv_lora <= 512
    float acc[kMaxAcc] = {0.0f, 0.0f};
    float m = -FLT_MAX, l = 0.0f;
    const bool vec4_ok = ((kv_lora | rope) & 3) == 0;
    for (int j0 = 0; j0 < L; j0 += kAttBlk) {
        const int n = min(kAttBlk, L - j0);
        float sc = -FLT_MAX;
        if (threadIdx.x < n) {
            const size_t row = static_cast<size_t>(j0 + threadIdx.x) * W;
            float a = 0.0f;
            if (vec4_ok) {
                const float4* qa4 = reinterpret_cast<const float4*>(qa);
                const float4* qp4 = reinterpret_cast<const float4*>(qp);
                if (cache_f32) {
                    const float4* cr4 = reinterpret_cast<const float4*>(static_cast<const float*>(cache) + row);
                    for (int k = 0; k < (kv_lora >> 2); ++k) {
                        const float4 qv = qa4[k], cv = cr4[k];
                        a += qv.x * cv.x + qv.y * cv.y + qv.z * cv.z + qv.w * cv.w;
                    }
                    const float4* cp4 = cr4 + (kv_lora >> 2);
                    for (int i = 0; i < (rope >> 2); ++i) {
                        const float4 qv = qp4[i], cv = cp4[i];
                        a += qv.x * cv.x + qv.y * cv.y + qv.z * cv.z + qv.w * cv.w;
                    }
                } else {
                    const uint2* cr4 = reinterpret_cast<const uint2*>(static_cast<const __half*>(cache) + row);
                    for (int k = 0; k < (kv_lora >> 2); ++k) {
                        const float4 qv = qa4[k];
                        const uint2 pk = cr4[k];
                        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                        a += qv.x * lo.x + qv.y * lo.y + qv.z * hi.x + qv.w * hi.y;
                    }
                    const uint2* cp4 = cr4 + (kv_lora >> 2);
                    for (int i = 0; i < (rope >> 2); ++i) {
                        const float4 qv = qp4[i];
                        const uint2 pk = cp4[i];
                        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                        a += qv.x * lo.x + qv.y * lo.y + qv.z * hi.x + qv.w * hi.y;
                    }
                }
            } else {
                for (int k = 0; k < kv_lora; ++k) a += qa[k] * ldc(cache, row + k, cache_f32);
                for (int i = 0; i < rope; ++i) a += qp[i] * ldc(cache, row + kv_lora + i, cache_f32);
            }
            sc = a * scale;
        }
        const float cm = block_max(sc, sm);
        const float mn = fmaxf(m, cm);
        const float corr = expf(m - mn);
        const float p = threadIdx.x < n ? expf(sc - mn) : 0.0f;
        pr[threadIdx.x] = p;
        const float ps = block_sum(p, sm);  // also the barrier that publishes pr
        l = l * corr + ps;
#pragma unroll
        for (int r = 0; r < kMaxAcc; ++r) acc[r] *= corr;
        m = mn;
#pragma unroll
        for (int r = 0; r < kMaxAcc; ++r) {
            const int k = threadIdx.x + r * kAttBlk;
            if (k < kv_lora) {
                float a = 0.0f;
                for (int i = 0; i < n; ++i) a += pr[i] * ldc(cache, static_cast<size_t>(j0 + i) * W + k, cache_f32);
                acc[r] += a;
            }
        }
        if (j0 + kAttBlk < L) l32_lds_barrier();
    }
#pragma unroll
    for (int r = 0; r < kMaxAcc; ++r) {
        const int k = threadIdx.x + r * kAttBlk;
        if (k < kv_lora) ctx[static_cast<size_t>(th) * kv_lora + k] = l > 0.0f ? (acc[r] / l) : 0.0f;
    }
}

// out[t][h][v] = (sum_k ctx[t][h][k] * wv_b[h][v][k]) * sigmoid(gate_logit[t][h]).  grid (N, H), block 128
__global__ void __launch_bounds__(128) mla_out_kernel(const float* __restrict__ ctx, const uint16_t* __restrict__ wv, const float* __restrict__ gate, float* __restrict__ out, int H, int vhead,
                               int kv_lora) {
    const int t = blockIdx.x, h = blockIdx.y, th = t * H + h;
    const int rows_per = (vhead + gridDim.z - 1) / gridDim.z, v0 = blockIdx.z * rows_per, v1 = min(vhead, v0 + rows_per);   // the rows of a head split over blockIdx.z
    extern __shared__ float cs[];
    const bool vec8 = (kv_lora & 7) == 0;
    if (vec8) {
        const float4* ctx4 = reinterpret_cast<const float4*>(ctx + static_cast<size_t>(th) * kv_lora);
        float4* cs4 = reinterpret_cast<float4*>(cs);
        for (int k = threadIdx.x; k < (kv_lora >> 2); k += blockDim.x) cs4[k] = ctx4[k];
    } else {
        for (int k = threadIdx.x; k < kv_lora; k += blockDim.x) cs[k] = ctx[static_cast<size_t>(th) * kv_lora + k];
    }
    l32_lds_barrier();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const float g = sigmoidf(gate[th]);
    for (int v = v0 + w; v < v1; v += nw) {
        const uint16_t* row = wv + (static_cast<size_t>(h) * vhead + v) * kv_lora;
        float a = 0.0f;
        if (vec8) {
            const uint4* row8 = reinterpret_cast<const uint4*>(row);
            const float4* cs4 = reinterpret_cast<const float4*>(cs);
            const int n8 = kv_lora >> 3;
#pragma unroll 2
            for (int k8 = lane; k8 < n8; k8 += 32) {
                const uint4 pk = row8[k8];
                const float4 c0 = cs4[k8 * 2];
                const float4 c1 = cs4[k8 * 2 + 1];
                a += c0.x * bf16f(pk.x & 0xffffu) + c0.y * bf16f(pk.x >> 16) +
                     c0.z * bf16f(pk.y & 0xffffu) + c0.w * bf16f(pk.y >> 16) +
                     c1.x * bf16f(pk.z & 0xffffu) + c1.y * bf16f(pk.z >> 16) +
                     c1.z * bf16f(pk.w & 0xffffu) + c1.w * bf16f(pk.w >> 16);
            }
        } else {
#pragma unroll 8
            for (int k = lane; k < kv_lora; k += 32) a += cs[k] * bf16f(row[k]);
        }
        a = warp_sum(a);
        if (lane == 0) out[static_cast<size_t>(th) * vhead + v] = a * g;
    }
}

// ============================================================================================ router (ALF-LB)
// One warp per token.  score = sigmoid(logit [+ add_bias]) + sel_bias; group score = sum of the top 2 scores of its group; the top `topk_group` groups
// stay; the `top_n` best masked scores are returned best first (ties: lower id first).  The weights (do_w) are the UNBIASED sigmoid of the chosen
// ones, / (sum + 1e-20) * scale.  top_n = top_k for the router, a longer list for the lookahead ranking.
// The same routing as alflb_kernel (same arithmetic, same tie-breaking: higher score first, then the lower expert id), one block of 256 threads per token instead of one warp:
// the group scores in parallel (a warp per group), the selected groups' experts compacted, and the top-n by RANK (an expert's rank = how many candidates beat it) instead of n argmax rounds.
__global__ void __launch_bounds__(256) alflb_par_kernel(const float* __restrict__ logits, const float* __restrict__ add_bias, const float* __restrict__ sel_bias, int E, int n_group, int topk_group,
                                                        int top_n, float scale, int do_w, int* __restrict__ out_idx, float* __restrict__ out_w) {
    if (E <= 0 || n_group <= 0 || n_group > 16 || E < n_group || (E % n_group) != 0 || topk_group <= 0 || topk_group > n_group || top_n <= 0 || top_n > 64) return;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    extern __shared__ float sh[];
    float* sig = sh;                    // [E]
    float* sc = sh + E;                 // [E]
    float* scc = sh + 2 * E;            // [ncand] scores of the candidates
    int* eid = reinterpret_cast<int*>(sh + 3 * E);   // [ncand] their expert ids
    __shared__ float gscore[16];
    __shared__ int gkeep[16], glist[16];
    __shared__ int chosen[64];
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = tid; e < E; e += blockDim.x) {
        const float z = lg[e] + (add_bias ? add_bias[e] : 0.0f);
        sig[e] = sigmoidf(z);
        sc[e] = sig[e] + sel_bias[e];
    }
    __syncthreads();
    const int per = E / n_group;
    for (int g = warp; g < n_group; g += nwarp) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = lane; i < per; i += 32) {
            const float v = sc[g * per + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
        warp_top2(m1, m2);
        if (lane == 0) gscore[g] = m1 + m2;
    }
    l32_lds_barrier();
    if (tid == 0) {
        for (int g = 0; g < n_group; ++g) gkeep[g] = 0;
        for (int k = 0; k < topk_group; ++k) {
            int best = -1;
            for (int g = 0; g < n_group; ++g)
                if (!gkeep[g] && (best < 0 || gscore[g] > gscore[best])) best = g;
            if (best < 0) best = 0;
            gkeep[best] = 1;
            glist[k] = best;
        }
    }
    if (tid < top_n) chosen[tid] = 0;
    l32_lds_barrier();
    const int ncand = topk_group * per;
    for (int c = tid; c < ncand; c += blockDim.x) {
        const int e = glist[c / per] * per + c % per;
        eid[c] = e;
        scc[c] = sc[e];
    }
    l32_lds_barrier();
    for (int c = tid; c < ncand; c += blockDim.x) {
        const float v = scc[c];
        const int e = eid[c];
        int r = 0;
        for (int f = 0; f < ncand; ++f) r += (scc[f] > v || (scc[f] == v && eid[f] < e)) ? 1 : 0;
        if (r < top_n) chosen[r] = e;
    }
    l32_lds_barrier();
    if (tid < top_n) out_idx[static_cast<size_t>(t) * top_n + tid] = chosen[tid];
    if (do_w && tid < top_n) {
        float tot = 0.0f;
        for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
        out_w[static_cast<size_t>(t) * top_n + tid] = sig[chosen[tid]] * (scale / (tot + 1e-20f));
    }
}

// ------------------------------------------------------------------------------------------------ fused router (decode, N = 1)
// rmsnorm (post_ln) + the fp32 gate GEMV + the ALF-LB routing in ONE launch, bit-identical to rmsnorm_kernel -> gemv_f32_kernel -> alflb_kernel:
//   * every block redoes the (tiny) rmsnorm with the identical code (256 threads, same reduction order) into shared memory; block 0 writes `cur` for the experts;
//   * 8 rows of the gate matrix per block, one warp per row, all 20 weight float4 of a lane loaded up front (memory-level parallelism) and summed in the same order as gemv_f32_kernel;
//   * the last block to finish (atomic counter, self-resetting) routes: group scores, top groups, top-8 by warp argmax rounds, weights.
#if defined(__CUDA_ARCH__)
#define L32_LDCG(p) __ldcg(p)                                       // CUDA (sm_86+): L2-coherent ld.global.cg after __threadfence()
#else
#define L32_LDCG(p) (*reinterpret_cast<const volatile float*>(p))   // RX 7800 XT (HIP): L2-coherent read after __threadfence()
#endif
constexpr int RF_D = 2560, RF_E = 512, RF_KV = RF_D / 128;
__global__ void __launch_bounds__(256) router_fused_kernel(const float* x, const float* __restrict__ gamma, float eps, float* cur, const float* __restrict__ gate_w,
                                                           const float* __restrict__ sel_bias, float* rlog, unsigned int* counter, int topk_group, float scale, int* out_idx,
                                                           float* out_w) {
    __shared__ __align__(16) float ys[RF_D];
    __shared__ float part[32];
    __shared__ float sig[RF_E], sc[RF_E];
    __shared__ float gscore[8], cv[8][8];
    __shared__ int ci[8][8], chosen[8];
    __shared__ int keep_mask, s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = blockIdx.x * 8 + warp;
    {   // token blockIdx.y: every pointer of the single-token kernel moved to its row
        const int tk = blockIdx.y;
        x += static_cast<size_t>(tk) * RF_D;
        cur += static_cast<size_t>(tk) * RF_D;
        rlog += static_cast<size_t>(tk) * RF_E;
        counter += tk;
        out_idx += tk * 8;
        out_w += tk * 8;
    }
    float4 w[RF_KV];
    const float4* wr = reinterpret_cast<const float4*>(gate_w + static_cast<size_t>(row) * RF_D);
#pragma unroll
    for (int j = 0; j < RF_KV; ++j) w[j] = __ldg(wr + lane + 32 * j);
    // rmsnorm: the code of rmsnorm_kernel (blockDim 256)
    float ss = 0.0f;
    for (int i = tid; i < RF_D; i += 256) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? part[tid] : 0.0f;
        v = warp_sum(v);
        if (tid == 0) part[0] = v;
    }
    __syncthreads();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(RF_D) + eps);
    {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* ys4_dst = reinterpret_cast<float4*>(ys);
        float4* cur4 = reinterpret_cast<float4*>(cur);
        for (int i = tid; i < RF_D / 4; i += 256) {
            const float4 xv = x4[i], gv = g4[i];
            const float4 yv = make_float4(xv.x * r * gv.x, xv.y * r * gv.y, xv.z * r * gv.z, xv.w * r * gv.w);
            ys4_dst[i] = yv;
            if (blockIdx.x == 0) cur4[i] = yv;
        }
    }
    __syncthreads();
    // the gate GEMV row of this warp: gemv_f32_kernel's arithmetic
    const float4* ys4 = reinterpret_cast<const float4*>(ys);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < RF_KV; ++j) {
        const float4 xv = ys4[lane + 32 * j];
        acc += w[j].x * xv.x + w[j].y * xv.y + w[j].z * xv.z + w[j].w * xv.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) rlog[row] = acc;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(counter, 1u);
        s_last = (prev == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // ---- the last block routes (alflb_kernel's arithmetic)
    for (int e = tid; e < RF_E; e += 256) {
        const float z = L32_LDCG(rlog + e);
        sig[e] = sigmoidf(z);
        sc[e] = sig[e] + sel_bias[e];
    }
    __syncthreads();
    {   // warp g = group g (64 experts)
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = lane; i < 64; i += 32) {
            const float v = sc[warp * 64 + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
        warp_top2(m1, m2);
        if (lane == 0) gscore[warp] = m1 + m2;
    }
    __syncthreads();
    if (tid == 0) {
        int mask = 0;
        for (int k = 0; k < topk_group && k < 8; ++k) {
            int best = -1;
            for (int g = 0; g < 8; ++g)
                if (!((mask >> g) & 1) && (best < 0 || gscore[g] > gscore[best])) best = g;
            if (best < 0) break;
            mask |= 1 << best;
        }
        keep_mask = mask;
    }
    __syncthreads();
    if ((keep_mask >> warp) & 1) {   // the top 8 of this group: warp argmax rounds (higher score first, then the lower expert id)
        float v0 = sc[warp * 64 + lane], v1 = sc[warp * 64 + lane + 32];
        const int i0 = warp * 64 + lane, i1 = i0 + 32;
        for (int k = 0; k < 8; ++k) {
            float bv = v0;
            int bi = i0;
            if (v1 > bv) { bv = v1; bi = i1; }
            warp_argmax(bv, bi);
            if (lane == 0) { cv[warp][k] = bv; ci[warp][k] = bi; }
            if (bi == i0) v0 = -INFINITY; else if (bi == i1) v1 = -INFINITY;
        }
    }
    __syncthreads();
    if (warp == 0) {   // the best 8 of the (at most 4 x 8) group candidates, by rank
        const int q = lane >> 3, kk = lane & 7;
        int g = -1, cnt = 0;
        for (int b = 0; b < 8; ++b)
            if ((keep_mask >> b) & 1) { if (cnt == q) g = b; ++cnt; }
        float v = -INFINITY;
        int id = 0x7FFFFFFF;
        if (g >= 0) { v = cv[g][kk]; id = ci[g][kk]; }
        int rank = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float vj = warp_bcast_f32(v, j);
            const int ij = warp_bcast_i32(id, j);
            rank += (vj > v || (vj == v && ij < id)) ? 1 : 0;
        }
        if (lane < 8) chosen[lane] = 0;
        __syncwarp();
        if (rank < 8) chosen[rank] = id;
        __syncwarp();
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sig[chosen[k]];
        const float wk = scale / (tot + 1e-20f);
        if (lane < 8) {
            out_idx[lane] = chosen[lane];
            out_w[lane] = sig[chosen[lane]] * wk;
        }
        if (lane == 0) *counter = 0u;
    }
}

__global__ void __launch_bounds__(32) alflb_kernel(const float* __restrict__ logits, const float* __restrict__ add_bias, const float* __restrict__ sel_bias, int E, int n_group, int topk_group,
                             int top_n, float scale, int do_w, int* __restrict__ out_idx, float* __restrict__ out_w) {
    if (E <= 0 || n_group <= 0 || n_group > 16 || E < n_group || (E % n_group) != 0 || topk_group <= 0 || topk_group > n_group || top_n <= 0 || top_n > 64) return;
    const int t = blockIdx.x, lane = threadIdx.x;
    extern __shared__ float sh[];
    float* sig = sh;
    float* sc = sh + E;
    unsigned char* flag = reinterpret_cast<unsigned char*>(sh + 2 * E);  // 1 = selectable, 2 = chosen
    __shared__ float gscore[16];
    __shared__ int gkeep[16];
    __shared__ int chosen[64];
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = lane; e < E; e += 32) {
        const float z = lg[e] + (add_bias ? add_bias[e] : 0.0f);
        sig[e] = sigmoidf(z);
        sc[e] = sig[e] + sel_bias[e];
    }
    __syncwarp();
    const int per = E / n_group;
    for (int g = 0; g < n_group; ++g) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = lane; i < per; i += 32) {
            const float v = sc[g * per + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
        warp_top2(m1, m2);
        if (lane == 0) gscore[g] = m1 + m2;
    }
    __syncwarp();
    if (lane == 0) {
        for (int g = 0; g < n_group; ++g) gkeep[g] = 0;
        for (int k = 0; k < topk_group; ++k) {
            int best = -1;
            for (int g = 0; g < n_group; ++g)
                if (!gkeep[g] && (best < 0 || gscore[g] > gscore[best])) best = g;
            if (best < 0) break;
            gkeep[best] = 1;
        }
    }
    __syncwarp();
    for (int e = lane; e < E; e += 32) flag[e] = gkeep[e / per] ? 1 : 0;
    __syncwarp();
    for (int it = 0; it < top_n; ++it) {
        float bv = -FLT_MAX;
        int bi = 0x7FFFFFFF;
        for (int e = lane; e < E; e += 32)
            if (flag[e] == 1 && sc[e] > bv) { bv = sc[e]; bi = e; }
        warp_argmax(bv, bi);
        if (bi == 0x7FFFFFFF) bi = 0;  // fewer selectable experts than top_n (cannot happen with the real shapes)
        if (lane == 0) { chosen[it] = bi; flag[bi] = 2; }
        __syncwarp();
    }
    if (lane < top_n) out_idx[static_cast<size_t>(t) * top_n + lane] = chosen[lane];
    if (lane + 32 < top_n) out_idx[static_cast<size_t>(t) * top_n + lane + 32] = chosen[lane + 32];
    if (do_w) {
        float tot = 0.0f;
        for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
        const float k = scale / (tot + 1e-20f);
        if (lane < top_n) out_w[static_cast<size_t>(t) * top_n + lane] = sig[chosen[lane]] * k;
    }
}

// ============================================================================================ SwiGLU
// post_silu: min(silu(g), lim) * clamp(u, -lim, lim)  (upstream BailingMoeV3MLP); else silu(min(g, lim)) * clamp(u).  lim <= 0: no clamp.
__device__ __forceinline__ float swiglu1(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fminf(siluf(g), lim) : siluf(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    return siluf(g) * u;
}
__global__ void __launch_bounds__(256) swiglu_kernel(const float* __restrict__ g, int gs, const float* __restrict__ u, int us, float lim, int post_silu, float* __restrict__ out, int os, int I) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < I) out[static_cast<size_t>(t) * os + i] = swiglu1(g[static_cast<size_t>(t) * gs + i], u[static_cast<size_t>(t) * us + i], lim, post_silu);
}

